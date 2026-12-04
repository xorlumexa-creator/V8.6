"""Design chat: change a part by chatting, optionally restricted to polygon regions drawn on the preview, and re-run the solvers.

  POST /design-region        script + region spec -> the region as the backend understands it (faces, micro-part, zone) [sync, fast]
  POST /design-chat-async    script + message (+ history, regions, solvers) -> job_id; poll the existing GET /job/{id}
  POST /design-diff          two scripts -> geometry diff
  GET  /design-chat-selftest known-answer check of the whole edit pipeline (uses a deterministic stand-in for the LLM)

Stateless: the client keeps the versions (the response carries script, hash, parent hash, STL). One message does:
  intent (edit / question / analysis) -> region(s) -> LLM edit -> build + retry on script errors -> local composition (everything outside the
  drawn region is restored from the previous design) -> geometry diff -> solvers (quick check, CFD + structure) -> optional auto-refine -> reply.
"""
import asyncio
import base64
import hashlib
import json
import os
import re
import time
import uuid

from fastapi import BackgroundTasks, Form, HTTPException

import design_region as DR

EDIT_VERBS = ("make", "add", "remove", "delete", "cut", "drill", "hole", "increase", "decrease", "reduce", "enlarge", "shrink", "thicken", "thin", "widen",
              "narrow", "lengthen", "shorten", "round", "fillet", "chamfer", "move", "shift", "rotate", "scale", "extend", "mirror", "replace", "change", "resize",
              "stiffen", "lighten", "pocket", "rib", "boss", "slot", "bevel", "taper", "smooth", "bigger", "smaller", "longer", "shorter", "wider", "taller", "lower", "raise")
RUN_WORDS = r"\b(run|simulate|simulation|analy[sz]e|analysis|test|check|evaluate|re-?run)\b"
RUN_WHAT = r"\b(cfd|flow|wind|air|aero|aerodynamic|stress|fea|load|solver|structural|strength|fluid)\b"


def classify_intent(message, mode="auto"):
    if mode in ("edit", "question", "analysis"):
        return mode
    m = (message or "").lower()
    has_edit = any(re.search(r"\b" + v, m) for v in EDIT_VERBS)
    asks = m.strip().endswith("?") or re.match(r"^\s*(what|why|how|which|where|is|are|does|do|show|tell|explain|give)\b", m)
    if re.search(RUN_WORDS, m) and re.search(RUN_WHAT, m) and not has_edit:
        return "analysis"
    if asks and not has_edit:
        return "question"
    return "edit"


def sha(script):
    return hashlib.sha1(script.encode()).hexdigest()[:12]


# ------------------------------------------------------------------------------------------------ prompts
def region_context(records):
    if not records:
        return ""
    lines = ["EDIT REGIONS: the user marked these areas on the part (millimetres, part coordinates). Change geometry ONLY inside them; everything outside is "
             "restored automatically from the previous design, so do not rescale, move or rebuild the rest of the part. Keep the same origin, units and the variable `result`."]
    for r in records:
        b = r["micro"]["bbox_mm"]
        c = [(b["min"][i] + b["max"][i]) / 2 for i in range(3)]
        lines.append(f"- {r['id']}: bbox min {b['min']} max {b['max']}; {r['micro']['volume_mm3']} mm3 of material, {r['micro']['faces']} faces {r['micro']['face_types']}; "
                     f"REGION_CENTER=({c[0]:.3f},{c[1]:.3f},{c[2]:.3f})")
    return "\n".join(lines)


def history_text(history, limit=6):
    out = []
    for h in (history or [])[-limit:]:
        role = "User" if h.get("role") == "user" else "Assistant"
        out.append(f"{role}: {str(h.get('content', ''))[:400]}")
    return "\n".join(out)


def edit_feedback(message, history, records, extra=None):
    parts = [f"THE ISSUE TO FIX IS A DESIGN CHANGE THAT THE USER (the owner of the design) REQUESTS. Apply exactly this change and nothing else. USER EDIT REQUEST: {message}"]
    if history:
        parts.append("CONVERSATION SO FAR:\n" + history_text(history))
    ctx = region_context(records)
    if ctx:
        parts.append(ctx)
    parts.append("Return the COMPLETE modified script. Keep the design a single valid solid. Do not change anything the user did not ask for.")
    if extra:
        parts.append(extra)
    return "\n\n".join(parts)


# ------------------------------------------------------------------------------------------------ the LLM stand-in used ONLY by the self-test / integration tests
async def fake_llm_script(prompt, previous_script=None, feedback=None):
    fb = feedback or ""
    m = re.search(r"REGION_CENTER=\(([^)]*)\)", fb)
    c = [float(v) for v in m.group(1).split(",")] if m else [0.0, 0.0, 0.0]
    low = fb.lower()
    add = ""
    if "hole" in low or "drill" in low:
        add += f"\nresult = as_solid(result) - Pos({c[0]}, {c[1]}, {c[2]}) * Cylinder(3, 200)\n"
    elif "boss" in low or "thicken" in low or "add" in low:
        add += f"\nresult = as_solid(result) + Pos({c[0]}, {c[1]}, {c[2]}) * Cylinder(4, 12)\n"
    if "also" in low:
        add += "\nresult = as_solid(result) - Pos(-15, 0, 0) * Cylinder(3, 200)\n"
    return (previous_script or "") + add


# ------------------------------------------------------------------------------------------------ pipeline pieces
async def llm_edit(ctx, base_script, message, history, records, name, extra=None, retries=2):
    """Ask the model for the edited script; rebuild on errors. Returns (script, obj, attempts)."""
    fb, prev, attempts = edit_feedback(message, history, records, extra), base_script, []
    for k in range(retries + 1):
        script = await ctx["llm_script"](f"Edit the existing design '{name}' as the user asks and return the complete script.", prev, fb)
        obj, err = await asyncio.to_thread(ctx["execute"], script)
        attempts.append({"attempt": k + 1, "ok": err is None and obj is not None, "error": None if err is None else str(err)[:300]})
        if err is None and obj is not None:
            return script, obj, attempts
        prev, fb = script, edit_feedback(message, history, records, f"YOUR LAST SCRIPT DID NOT BUILD. Fix it. Error: {str(err)[:500]}")
    raise ValueError("the model could not produce a script that builds after " + str(retries + 1) + " attempts: " + str(attempts[-1]["error"]))


async def evaluate(ctx, script, obj, p, progress):
    """Run the solvers the caller asked for. Returns {quick, cfd (full cfd_refine result), passed, reasons, hints}."""
    an = p.get("analysis") or {}
    name, material = p.get("part_name", "part"), p.get("material", "aluminum_6061")
    out = {"quick": None, "cfd": None, "reasons": [], "hints": [], "warnings": []}
    qopt = an.get("quick", True)                              # true | false | {"force_n": 200, "force_dir": "z"}: the user's own load for the quick check
    if qopt and ctx.get("mesh") and ctx.get("analysis_fn"):
        progress(stage="quick check (mesh, health, analytical structure)")
        qo = qopt if isinstance(qopt, dict) else {}
        force_n, force_dir = float(qo.get("force_n", 1000.0)), str(qo.get("force_dir", "z"))
        gate = bool(an.get("quick_gate", not an.get("cfd")))
        try:
            mesh, _ = await ctx["mesh"](obj)
            res = await ctx["analysis_fn"](mesh, name, name, material, force_n, force_dir, 25.0, None, "machined", 0.99, False, cad_obj=obj)
            q = ctx["quality"](res, 75.0, 0, 2, 1.0)
            out["quick"] = {"passed": bool(q["passed"]), "score": q["score"], "reasons": q["reasons"], "load": f"{force_n:g} N along {force_dir}", "gates_verdict": gate}
            if not q["passed"]:
                if an.get("cfd") and not an.get("quick_gate"):
                    out["warnings"].append("quick check (informational: it assumes a generic load, not your CFD case): " + "; ".join(q["reasons"][:2]))
                else:
                    out["reasons"] += [f"quick check: {r}" for r in q["reasons"]]
        except Exception as e:
            out["warnings"].append(f"quick check could not run: {type(e).__name__}: {str(e)[:160]}")
    if an.get("cfd"):
        import cfd_refine
        c = an["cfd"]
        params = {"script": script, "part_name": name, "material": material, "flow": c["flow"], "fixed": c["fixed"], "criteria": c.get("criteria") or {},
                  "load_scale": c.get("load_scale", 1.0), "fsi": c.get("fsi") or {}}
        progress(stage="CFD + structure")
        r = await asyncio.to_thread(cfd_refine.analyze, ctx, params)
        out["cfd"] = r
        if not r["refinement"]["passed_quality_gate"]:
            out["reasons"] += r["refinement"]["final_reasons"]
        out["hints"] += (r.get("combined") or {}).get("hints", [])
        out["warnings"] += (r.get("combined") or {}).get("warnings", [])
    out["passed"] = not out["reasons"]
    return out


def deltas(previous, current_cfd):
    """Change against the previous version's solver numbers (the client sends them back in `previous`)."""
    try:
        pc, cc = (previous or {}).get("combined"), (current_cfd or {}).get("combined")
        if not pc or not cc:
            return None
        pick = lambda c: {"safety_factor": c["structure"]["safety_factor"], "von_mises_mpa": c["structure"]["von_mises_mpa"], "deflection_mm": c["structure"]["deflection_mm"],
                          "drag_n": c["fluid"].get("drag_n"), "lift_n": c["fluid"].get("lift_n")}
        a, b = pick(pc), pick(cc)
        sig = lambda x: float(f"{x:.4g}")
        return {k: {"before": sig(a[k]), "after": sig(b[k]), "change_pct": None if abs(a[k]) < 1e-3 else round(100.0 * (b[k] - a[k]) / abs(a[k]), 2)}
                for k in a if b[k] is not None and a[k] is not None}
    except Exception:
        return None


def _g(v, n=3):
    return v if v is None else float(f"{v:.{n}g}")


def build_reply(intent, diff, regions, ev, dl, notes, discarded):
    lines = []
    where = ("inside " + ", ".join(r["id"] for r in regions)) if regions else "on the whole part"
    if diff:
        lines.append(f"Done. I changed the design {where}: removed {diff['removed_mm3']} mm3 and added {diff['added_mm3']} mm3 "
                     f"({diff['volume_change_pct']}% volume" + (f", {diff['mass_change_g']:+g} g" if diff.get("mass_change_g") is not None else "") + ").")
    if discarded and discarded > 1.0:
        lines.append(f"The edit also wanted to change {discarded:.0f} mm3 outside your region. I kept that part of the design unchanged; widen the region if you want it changed.")
    if ev.get("quick"):
        qk = ev["quick"]
        lines.append(f"Quick check ({qk['load']}{'' if qk['gates_verdict'] else ', informational'}): "
                     f"{'pass' if qk['passed'] else ('FAIL' if qk['gates_verdict'] else 'flags ' + str(len(qk['reasons'])) + ' issue(s)')} (health {qk['score']}).")
    if ev.get("cfd"):
        cb = ev["cfd"].get("combined") or {}
        s, f = cb.get("structure", {}), cb.get("fluid", {})
        lines.append(f"CFD + structure: {'pass' if ev['cfd']['refinement']['passed_quality_gate'] else 'FAIL'}; safety factor {_g(s.get('safety_factor'))}, "
                     f"drag {_g(f.get('drag_n'))} N, lift {_g(f.get('lift_n'))} N.")
    if dl:
        lines.append("Compared with the previous version: " + "; ".join(f"{k.replace('_', ' ')} {v['before']} -> {v['after']}" + (f" ({v['change_pct']:+g}%)" if v["change_pct"] is not None else "") for k, v in list(dl.items())[:4]) + ".")
    if ev["reasons"]:
        lines.append("Not passing: " + "; ".join(ev["reasons"][:3]) + ".")
    for h in ev["hints"][:2]:
        lines.append("Suggestion: " + h)
    lines += notes
    return " ".join(lines) if lines else "Done."


def answer_question(ctx, message, previous, base_obj, material, MATERIALS):
    """Answer from the last solver results; no new computation."""
    m = message.lower()
    facts, cb = [], (previous or {}).get("combined")
    dens = (MATERIALS.get(material) or {}).get("density_g_cm3") or (MATERIALS.get(material) or {}).get("density")
    if re.search(r"\b(mass|weight|heavy)\b", m) and dens:
        facts.append(f"The part is {round(base_obj.volume * dens * 1e-3, 2)} g ({round(base_obj.volume, 1)} mm3 of {material}).")
    if re.search(r"\bvolume\b", m):
        facts.append(f"Volume: {round(base_obj.volume, 1)} mm3.")
    if cb:
        s, f = cb["structure"], cb["fluid"]
        if re.search(r"\b(safe|safety|stress|von mises|strong|strength|fail|break)", m):
            facts.append(f"Safety factor {s['safety_factor']}, peak von Mises {s['von_mises_mpa']} MPa at {s.get('hotspot_mm')} mm.")
        if re.search(r"\b(deflect|bend|stiff|flex)", m):
            facts.append(f"Maximum deflection {s['deflection_mm']} mm.")
        if re.search(r"\b(drag|lift|cd|aero|wind|flow|air)", m):
            facts.append(f"Drag {f.get('drag_n')} N, lift {f.get('lift_n')} N, Cd {f.get('Cd')}.")
        if re.search(r"\b(zone|where|region|hotspot)", m) and cb.get("zones"):
            z = cb["zones"]
            facts.append("Failure/flow zones: " + "; ".join(f"{c['structural_zone']} ({c['status']}, {c['peak_vm_mpa']} MPa at {c['at_mm']}) driven by {c['driver']}" for c in z.get("coupled", [])[:3]) + ".")
        if re.search(r"\b(improve|suggest|better|hint|advice|should)", m):
            facts += cb.get("hints", [])[:3]
    return " ".join(facts) if facts else None


async def run_chat(ctx, p, progress):
    t0 = time.time()
    name, material = p.get("part_name", "part"), p.get("material", "aluminum_6061")
    MATERIALS = ctx["MATERIALS"]
    progress(stage="reading the design")
    base_obj, err = await asyncio.to_thread(ctx["execute"], p["script"])
    if err or base_obj is None:
        return {"ok": False, "stage": "base", "reason": f"the current design does not build: {str(err)[:300]}"}
    intent = classify_intent(p.get("message", ""), p.get("mode", "auto"))
    base_hash = sha(p["script"])
    if intent == "question":
        ans = answer_question(ctx, p["message"], p.get("previous"), base_obj, material, MATERIALS)
        if ans is None and ctx.get("llm_text") and p.get("previous"):
            ans = await ctx["llm_text"]("You answer questions about an engineering design using ONLY the solver results given. Be brief and specific.",
                                        [{"role": "user", "content": f"Results: {json.dumps(p['previous'].get('combined'))[:6000]}\n\nQuestion: {p['message']}"}])
        return {"ok": True, "intent": "question", "reply": ans or "I have no solver results for this design yet: ask me to run the analysis first.", "version": None}
    dens = (MATERIALS.get(material) or {}).get("density_g_cm3") or (MATERIALS.get(material) or {}).get("density")
    final_script, final_obj, new_script_raw, attempts, records, discarded, diff, zone_union = p["script"], base_obj, None, [], [], None, None, None
    if intent == "edit":
        # ---- regions -> zones
        specs = []
        if p.get("regions"):
            progress(stage="selecting the region")
            descs = await asyncio.to_thread(ctx["TP"].describe_faces, base_obj)
            V = tris = None
            for i, rs in enumerate(p["regions"]):
                if rs.get("type") == "screen_polygon" and tris is None:
                    V, T = await asyncio.to_thread(DR.tessellate, base_obj)
                    tris = DR.tri_corners(V, T)
                try:
                    rec, zs, micro = await asyncio.to_thread(DR.region_from_spec, base_obj, rs, descs, tris, False, i)
                except (ValueError, KeyError) as e:
                    return {"ok": False, "stage": "region", "reason": f"region {rs.get('id', i + 1)}: {e}"}
                records.append(rec)
                specs.append(rec["zone"])
                zone_union = zs if zone_union is None else zone_union + zs
        # ---- the edit
        progress(stage="asking the model for the edit")
        try:
            new_script_raw, raw_obj, attempts = await llm_edit(ctx, p["script"], p["message"], p.get("history"), records, name)
        except ValueError as e:
            return {"ok": False, "stage": "llm", "reason": str(e)}
        if specs:
            progress(stage="building the local edit")
            final_script = DR.compose_local_edit(p["script"], new_script_raw, specs, ctx["rename"])
            final_obj, err = await asyncio.to_thread(ctx["execute"], final_script)
            if err or final_obj is None:
                return {"ok": False, "stage": "compose", "reason": f"the local edit did not build: {str(err)[:300]}"}
            raw_diff = await asyncio.to_thread(DR.diff_report, base_obj, raw_obj, zone_union)
            discarded = raw_diff.get("changed_outside_zone_mm3")
        else:
            final_script, final_obj = new_script_raw, raw_obj
        progress(stage="checking the geometry")
        try:
            valid = bool(final_obj.is_valid) and final_obj.volume > 0
        except Exception:
            valid = False
        if not valid:
            return {"ok": False, "stage": "geometry", "reason": "the edited design is not a valid solid"}
        diff = await asyncio.to_thread(DR.diff_report, base_obj, final_obj, zone_union, dens)
    # ---- solvers
    ev = await evaluate(ctx, final_script, final_obj, p, progress)
    iterations = [{"iteration": 0, "passed": ev["passed"], "reasons": ev["reasons"][:4]}]
    best = (ev["passed"], final_script, final_obj, ev, diff, new_script_raw)
    n_auto = int((p.get("analysis") or {}).get("auto_refine", 0) or 0) if intent == "edit" else 0
    for k in range(min(n_auto, 3)):
        if best[3]["passed"]:
            break
        progress(stage=f"auto-refine {k + 1}")
        fixp = "SOLVER FEEDBACK on your previous attempt (it did not pass): " + "; ".join(best[3]["reasons"][:4]) + ". " + " ".join(best[3]["hints"][:3])
        try:
            ns, nobj, att = await llm_edit(ctx, new_script_raw or p["script"], p["message"], p.get("history"), records, name, extra=fixp)
        except ValueError:
            break
        fs = DR.compose_local_edit(p["script"], ns, [r["zone"] for r in records], ctx["rename"]) if records else ns
        fo, err = await asyncio.to_thread(ctx["execute"], fs)
        if err or fo is None:
            break
        ev2 = await evaluate(ctx, fs, fo, p, progress)
        iterations.append({"iteration": k + 1, "passed": ev2["passed"], "reasons": ev2["reasons"][:4]})
        if ev2["passed"] or len(ev2["reasons"]) < len(best[3]["reasons"]):
            new_script_raw = ns
            diff = await asyncio.to_thread(DR.diff_report, base_obj, fo, zone_union, dens)
            best = (ev2["passed"], fs, fo, ev2, diff, ns)
    _, final_script, final_obj, ev, diff, new_script_raw = best
    dl = deltas(p.get("previous"), ev.get("cfd"))
    notes = [f"({len(iterations) - 1} auto-refine round(s) were used.)"] if len(iterations) > 1 else []
    progress(stage="preparing the result")
    stl = await asyncio.to_thread(DR.stl_b64, final_obj)
    micro_stl = None
    if records:
        try:
            _, micro = await asyncio.to_thread(lambda: (None, final_obj & zone_union))
            micro_stl = await asyncio.to_thread(DR.stl_b64, micro)
        except Exception:
            micro_stl = None
    reply = build_reply(intent, diff, records, ev, dl, notes, discarded)
    verdict_src = ev.get("cfd")
    return {"ok": True, "intent": intent, "reply": reply,
            "version": {"script": final_script, "hash": sha(final_script), "parent_hash": base_hash, "stl_base64": stl, "micro_stl_base64": micro_stl,
                        "summary": (p.get("message") or "")[:140]},
            "regions": [{k: v for k, v in r.items() if k not in ("surface_points_mm",)} for r in records], "diff": diff,
            "discarded_outside_change_mm3": discarded, "llm_attempts": attempts,
            "passed": ev["passed"], "reasons": ev["reasons"], "quick": ev["quick"], "combined": (verdict_src or {}).get("combined"),
            "refinement": (verdict_src or {}).get("refinement"), "deltas": dl, "hints": ev["hints"], "warnings": ev["warnings"], "auto_refine": iterations,
            "timings": {"total_s": round(time.time() - t0, 1)}}


# ------------------------------------------------------------------------------------------------ routes
def install(app, ctx):
    """ctx = the common backend ctx (see apply_hook) plus llm_script, llm_text, mesh, analysis_fn, quality, rename."""
    JOB_STORE, san = ctx["JOB_STORE"], ctx["sanitize"]
    if os.environ.get("DESIGN_CHAT_FAKE_LLM") == "1":                         # tests only
        ctx = dict(ctx, llm_script=fake_llm_script)

    @app.post("/design-region")
    async def design_region(script: str = Form(...), region: str = Form(...), include_micro: bool = Form(False)):
        try:
            spec = json.loads(region)
        except ValueError:
            raise HTTPException(400, "region must be JSON")
        obj, err = await asyncio.to_thread(ctx["execute"], script)
        if err or obj is None:
            raise HTTPException(422, f"the design does not build: {str(err)[:300]}")
        try:
            descs = await asyncio.to_thread(ctx["TP"].describe_faces, obj)
            rec, zs, micro = await asyncio.to_thread(DR.region_from_spec, obj, spec, descs, None, include_micro, 0)
        except (ValueError, KeyError) as e:
            raise HTTPException(422, str(e))
        return {"ok": True, "region": rec}

    @app.post("/design-chat-async")
    async def design_chat_async(background_tasks: BackgroundTasks, script: str = Form(...), message: str = Form(...), history: str = Form("[]"),
                                regions: str = Form("[]"), material: str = Form("aluminum_6061"), part_name: str = Form("part"), analysis: str = Form("{}"),
                                previous: str = Form("{}"), mode: str = Form("auto")):
        try:
            p = {"script": script, "message": message, "history": json.loads(history or "[]"), "regions": json.loads(regions or "[]"), "material": material,
                 "part_name": part_name, "analysis": json.loads(analysis or "{}"), "previous": json.loads(previous or "{}") or None, "mode": mode}
        except ValueError as e:
            raise HTTPException(400, f"history, regions, analysis and previous must be JSON: {e}")
        if len(message.strip()) < 2:
            raise HTTPException(400, "message is empty")
        if len(message) > 4000 or len(script) > 400_000:
            raise HTTPException(413, "message (4000 chars) or script (400 kB) too long")
        if len(p["regions"]) > 6 or any(len(r.get("polygon_px") or r.get("points") or []) > 300 for r in p["regions"] if isinstance(r, dict)):
            raise HTTPException(400, "at most 6 regions of at most 300 points each")
        if not isinstance(p["history"], list) or len(p["history"]) > 100:
            raise HTTPException(400, "history must be a list of at most 100 turns")
        running = [j for j, v in JOB_STORE.items() if v.get("status") == "running" and time.time() - v.get("created", 0) < 5400]
        if len(running) >= ctx["max_jobs"]:
            raise HTTPException(409, f"{len(running)} job(s) already running (job {running[0]}). Jobs run one at a time on this server.")
        job_id = str(uuid.uuid4())
        JOB_STORE[job_id] = {"status": "running", "created": time.time(), "filename": f"chat:{part_name}"[:80]}

        async def run_job():
            ctx["job_id_var"].set(job_id)
            try:
                r = await run_chat(ctx, p, ctx["progress"])
                JOB_STORE[job_id] = {"status": "complete", "result": r, "created": time.time()}
            except Exception as e:
                JOB_STORE[job_id] = {"status": "error", "error": f"{type(e).__name__}: {e}", "created": time.time()}
        background_tasks.add_task(run_job)
        return {"job_id": job_id, "status": "running", "message": "Design chat started. Poll GET /job/{job_id}."}

    @app.post("/design-diff")
    @san
    async def design_diff(script_a: str = Form(...), script_b: str = Form(...), material: str = Form("aluminum_6061")):
        a, ea = await asyncio.to_thread(ctx["execute"], script_a)
        b, eb = await asyncio.to_thread(ctx["execute"], script_b)
        if ea or eb or a is None or b is None:
            raise HTTPException(422, f"a script does not build: {str(ea or eb)[:300]}")
        d = (ctx["MATERIALS"].get(material) or {}).get("density_g_cm3")
        return {"ok": True, "diff": await asyncio.to_thread(DR.diff_report, a, b, None, d)}

    @app.get("/design-chat-selftest")
    @san
    async def design_chat_selftest():
        """Whole edit pipeline with a deterministic stand-in for the LLM: a hole drilled in the drawn region must exist, a change the 'model'
        also makes outside the region must be discarded, and the result must be a script that builds again."""
        tctx = dict(ctx, llm_script=fake_llm_script)
        base = "from build123d import *\nresult = Box(40, 30, 10)\n"
        p = {"script": base, "message": "drill a hole here and also change the left side", "regions": [{"type": "bbox", "min": [5, -5, -6], "max": [15, 5, 6]}],
             "analysis": {"quick": False}, "mode": "edit"}
        r = await run_chat(tctx, p, lambda **k: None)
        if not r.get("ok"):
            return {"ok": False, "reason": r.get("reason")}
        hole = 3.141592653589793 * 9 * 10
        again, err = await asyncio.to_thread(ctx["execute"], r["version"]["script"])
        checks = {"hole_inside_region": abs(r["diff"]["removed_mm3"] - hole) < 3, "nothing_changed_outside_region": bool(r["diff"].get("local")),
                  "outside_change_was_discarded": (r.get("discarded_outside_change_mm3") or 0) > 100, "version_script_rebuilds": err is None and abs(again.volume - (12000 - hole)) < 3,
                  "has_parent_hash": r["version"]["parent_hash"] == sha(base), "micro_part_returned": bool(r["version"]["micro_stl_base64"])}
        return {"ok": all(checks.values()), "checks": checks, "diff": r["diff"], "discarded_outside_change_mm3": r.get("discarded_outside_change_mm3"), "reply": r["reply"]}
