"""LOGE endpoints for the Lumexa backend.

  POST /organic-generate-async  prompt -> (LLM structural architect) skeleton spec -> size -> build -> verify -> [CFD]    -> job
  POST /organic-build-async     spec   -> size (optional) -> build -> verify -> [CFD]                                    -> job
  POST /organic-edit-async      spec + chat message (or ops) -> edited spec -> LOCAL regeneration -> verify -> [CFD]     -> job
  POST /organic-grow            root + attractor points -> skeleton (space colonization, pipe-model radii)               [sync]
  GET  /organic-selftest        known-answer check of the whole chain (deterministic stand-in for the LLM)
Poll the existing GET /job/{id}. The spec (skeleton + interfaces + fields + loads) is the editable source of truth; the mesh is a product of it.
"""
import asyncio
import base64
import hashlib
import json
import math
import os
import re
import time
import uuid
from collections import OrderedDict

import numpy as np
from fastapi import BackgroundTasks, Form, HTTPException

from . import engine as E
from . import frame as FR
from . import growth as G
from . import skeleton as S

ARCHITECT_PROMPT = """You are the structural architect of Lumexa's organic geometry engine. Turn the user's request into ONE JSON design specification and return ONLY that JSON (no markdown, no commentary).

Units: millimetres, newtons, MPa. Coordinates are in one right-handed frame; keep the whole part inside a 300 mm envelope unless asked otherwise.
{
 "name": "short name",
 "material": "aluminum_6061",                      // a Lumexa material key
 "skeleton": {
   "nodes":    {"n0": {"pos": [x,y,z], "r": radius_mm}, ...},          // junctions, mounts, hubs, endpoints; r is the default radius at the node
   "branches": {"b1": {"a": "n0", "b": "n1", "role": "main|support|rib|channel|arm|strut",
                       "r_a": optional, "r_b": optional,               // radius at each end (taper); defaults to the node radii
                       "via": [[x,y,z], ...],                           // optional points to make the branch curved
                       "wall": optional}},                              // channel/hollow branches: wall thickness (the bore is open at both ends)
   "blend_mm": 2-6                                                      // smoothing of the junctions
 },
 "interfaces": [                                                         // EXACT mechanical features, kept as exact geometry
   {"id": "seat", "type": "bearing_seat|hole|threaded_hole|boss|flat_pad", "center": [x,y,z], "axis": [x,y,z],   // axis = outward normal of the mating face
    "diameter": mm, "depth": mm, "boss_diameter": mm, "tolerance_mm": 0.02,
    "pitch": mm (threaded_hole), "size": [w,h] and "thickness" (flat_pad)}
 ],
 "loads":    [{"node": "n3", "force": [fx,fy,fz], "moment": [mx,my,mz]}],   // the real service loads, applied at nodes
 "supports": ["n0"],                                                         // fixed nodes (where the part is held); at least one
 "lattice":  null | {"type": "gyroid|schwarz_p|diamond", "cell_mm": 6, "thickness_mm": 0.8, "skin_mm": 1.5},
 "constraints": {"target_sf": 2.0, "min_wall_mm": 1.0, "max_mass_g": null}
}
Rules: every branch joins two existing nodes; the skeleton is connected; radii are 0.5-40 mm and a branch may not change radius faster than 45 degrees; channels need wall < radius;
place every load and support on a node; mounting features go on nodes (the interface centre should be at or near that node) with the axis pointing away from the body;
size radii so that the structure can carry the loads with the target safety factor (they will be refined automatically). Prefer few, well-placed branches over many."""

ENGINE_CACHE = max(1, int(os.environ.get("LOGE_ENGINE_CACHE", "3")))              # designs whose field cache is kept for fast local edits

SECTIONS = ("skeleton", "interfaces", "loads", "supports", "lattice", "skin", "reinforce", "constraints", "resolution", "material", "name")


# ------------------------------------------------------------------------------------------------ helpers
def _js(o):
    if isinstance(o, dict):
        return {k: _js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_js(v) for v in o]
    if isinstance(o, np.ndarray):
        return _js(o.tolist())
    if isinstance(o, (np.floating,)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def spec_key(spec):
    return hashlib.sha1(json.dumps({k: spec.get(k) for k in SECTIONS if k != "name"}, sort_keys=True, default=float).encode()).hexdigest()[:12]


def extract_json(text):
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", t, re.S)
    if m:
        t = m.group(1)
    else:
        a, b = t.find("{"), t.rfind("}")
        if a < 0 or b <= a:
            raise ValueError("the model did not return JSON")
        t = t[a:b + 1]
    return json.loads(re.sub(r"//[^\n]*", "", t) if "//" in t and '"//' not in t else t)


def parse_ops(raw):
    """The language model's answer -> a non-empty list of operation objects, or None when it is not one."""
    try:
        o = json.loads(raw[raw.find("["):raw.rfind("]") + 1])
    except Exception:
        return None
    return o if isinstance(o, list) and o and all(isinstance(x, dict) and "op" in x for x in o) else None


def validate_spec(spec):
    """Returns a list of error strings (empty = usable). Builds the skeleton and interfaces, and checks loads and supports."""
    errs = []
    try:
        sk = S.Skeleton.from_dict(spec)
        errs += sk.errors
    except Exception as e:
        return [f"skeleton: {type(e).__name__}: {e}"]
    if errs:
        return errs
    for i in spec.get("interfaces", []) or []:
        try:
            E.Interface(i)
        except Exception as e:
            errs.append(f"interface {i.get('id', i.get('type'))}: {e}")
    for ld in spec.get("loads", []) or []:
        if ld.get("node") not in sk.nodes:
            errs.append(f"load on unknown node {ld.get('node')!r} (nodes: {sorted(sk.nodes)})")
    for s_ in spec.get("supports", []) or []:
        if (s_ if isinstance(s_, str) else s_.get("node")) not in sk.nodes:
            errs.append(f"support on unknown node {s_!r}")
    if spec.get("loads") and not spec.get("supports"):
        errs.append("loads are given but no support: the structure must be held somewhere")
    return errs


def material_for(MATERIALS, key):
    m = MATERIALS.get(key) or MATERIALS["aluminum_6061"]
    return {"E_mpa": m["youngs_modulus_gpa"] * 1000.0, "nu": m.get("poissons_ratio", 0.3), "yield_mpa": m["yield_strength_mpa"], "density_g_cm3": m["density"], "min_wall_mm": m.get("min_wall_mm")}


async def fake_architect(system, turns, max_tokens=4000, temperature=0.2):
    """Deterministic stand-in for the LLM (self-test / integration tests only)."""
    return json.dumps({
        "name": "Y bracket", "material": "aluminum_6061",
        "skeleton": {"nodes": {"n0": {"pos": [0, 0, 0], "r": 7}, "n1": {"pos": [0, 0, 45], "r": 5}, "n2": {"pos": [-32, 0, 80], "r": 3.5}, "n3": {"pos": [32, 0, 80], "r": 3.5}},
                     "branches": {"b1": {"a": "n0", "b": "n1", "role": "main"}, "b2": {"a": "n1", "b": "n2", "role": "arm"}, "b3": {"a": "n1", "b": "n3", "role": "arm"}}, "blend_mm": 3.0},
        "interfaces": [{"id": "seat", "type": "bearing_seat", "center": [0, 0, -9], "axis": [0, 0, -1], "diameter": 16.0, "depth": 6.0, "boss_diameter": 26.0, "tolerance_mm": 0.02}],
        "loads": [{"node": "n2", "force": [0, 0, -60]}, {"node": "n3", "force": [0, 0, -90]}], "supports": ["n0"],
        "constraints": {"target_sf": 2.5, "min_wall_mm": 1.0}, "resolution": {"voxel_mm": 0.8}})


async def ask_architect(ctx, prompt, extra="", retries=2):
    llm = ctx["llm_text"]
    msg = prompt + ("\n\n" + extra if extra else "")
    last = None
    for k in range(retries + 1):
        raw = await llm(ARCHITECT_PROMPT, [{"role": "user", "content": msg}], 4000, 0.2)
        try:
            spec = extract_json(raw)
            errs = validate_spec(spec)
        except Exception as e:
            spec, errs = None, [f"unreadable answer: {e}"]
        if not errs:
            return spec
        last = errs
        msg = prompt + "\n\nYOUR PREVIOUS SPECIFICATION WAS REJECTED. Fix exactly these problems and return the full JSON again:\n- " + "\n- ".join(errs[:8])
    raise ValueError("the architect could not produce a valid specification: " + "; ".join(last[:4]))


# ------------------------------------------------------------------------------------------------ the pipeline
def run_pipeline(ctx, spec, opts, progress, engines, parent_key=None):
    """Blocking. spec -> (size) -> build/regenerate -> verify -> [CFD] -> result dict."""
    t0 = time.time()
    MATERIALS = ctx["MATERIALS"]
    mat_key = spec.get("material") or opts.get("material") or "aluminum_6061"
    mat = material_for(MATERIALS, mat_key)
    cons = dict(spec.get("constraints") or {}, **(opts.get("constraints") or {}))
    sk = S.Skeleton.from_dict(spec)
    loads, supports = spec.get("loads") or [], spec.get("supports") or []
    frame_res, size_hist, sized = None, None, False
    if loads and supports:
        progress(stage="structural frame analysis")
        if opts.get("size", True):
            sk2, size_hist, frame_res = FR.auto_size(sk, mat, loads, supports, target_sf=float(cons.get("target_sf", 2.0)), lighten=bool(opts.get("lighten", True)))
            if sk2.hash() != sk.hash():
                spec = dict(spec, skeleton=sk2.to_dict())
                sk, sized = sk2, True
        else:
            frame_res = FR.analyse(sk, mat, loads, supports)
    progress(stage="building the organic geometry")
    eng = engines.get(parent_key) if parent_key else None
    wall_limit = float(cons.get("min_wall_mm") or 0) or None
    t1 = time.time()
    if eng is not None:
        rep = eng.regenerate(spec, wall_limit)
    else:
        eng = E.OrganicEngine(spec, density_g_cm3=mat["density_g_cm3"])
        rep = eng.build(wall_limit)
    key = spec_key(spec)
    engines[key] = eng
    engines.move_to_end(key)
    while len(engines) > ENGINE_CACHE:
        engines.popitem(last=False)
    # ---- verdict
    checks, hints = [], []
    checks.append({"name": "watertight solid", "pass": bool(rep["watertight"]) and rep["components"] >= 1, "value": f"{rep['components']} component(s), genus {rep['genus']}"})
    if rep["components"] > 1:
        hints.append(f"The solid has {rep['components']} separate pieces: connect them with a branch, or check that every interface touches the body.")
    failed_prefixes = []
    for ch in rep["interfaces"]:
        val = next((ch[k] for k in ("measured_diameter_mm", "max_plane_deviation_mm", "reason") if ch.get(k) is not None), None)      # 0.0 is a valid value
        checks.append({"name": f"interface {ch['id']}", "pass": bool(ch.get("ok")), "value": val})
        if not ch.get("ok"):
            failed_prefixes.append(f"interface {ch['id']}:")
            proud = ch.get("protrusion_beyond_face_mm") or 0.0
            if proud > ch.get("tolerance_mm", 0.02):
                hints.append(f"Interface {ch['id']}: body material stands {proud} mm proud of the mating face inside its footprint (or another feature does): "
                             f"set \"trim\": true on this interface, or move its centre onto the surface.")
            else:
                hints.append(f"Interface {ch['id']} is out of tolerance or not on the body: {ch.get('reason') or ch}")
    if frame_res:
        tsf = float(cons.get("target_sf", 2.0))
        checks.append({"name": "structural safety factor (frame)", "pass": frame_res["safety_factor"] >= tsf * 0.98, "value": round(frame_res["safety_factor"], 3), "limit": tsf})
        if frame_res["safety_factor"] < tsf * 0.98:
            cb = frame_res["critical_branch"]
            hints.append(f"Branch {cb} is critical (safety factor {frame_res['branch_safety_factor'][cb]}): enlarge it by about {100 * ((tsf / frame_res['safety_factor']) ** (1 / 3) - 1):.0f}% or run with size=true.")
        elif frame_res["safety_factor"] > 2.5 * tsf and not opts.get("size", True):
            hints.append(f"The structure is {frame_res['safety_factor'] / tsf:.1f}x stronger than needed: run with size=true to remove material.")
    if wall_limit and rep.get("wall"):
        pct = rep["wall"]["thin_volume_pct"]
        checks.append({"name": f"wall >= {wall_limit} mm", "pass": pct < 1.0, "value": f"{pct}% of the volume is thinner", "limit": "1%"})
        if pct >= 1.0:
            hints.append(f"{pct}% of the volume is thinner than {wall_limit} mm (knife edges where rounded ends meet bores, or very thin branches): thicken those branches or open the ends.")
    if cons.get("max_mass_g") and rep.get("mass_g"):
        checks.append({"name": "mass", "pass": rep["mass_g"] <= float(cons["max_mass_g"]), "value": rep["mass_g"], "limit": cons["max_mass_g"]})
    for w in rep["warnings"]:
        if not any(w.startswith(p) for p in failed_prefixes):               # the engine repeats failed interfaces: already hinted above
            hints.append(w)
    # ---- optional CFD on the finished mesh (the cfd service takes STL)
    cfd = None
    if opts.get("cfd"):
        import cfd_refine
        progress(stage="CFD on the organic mesh")
        flow = dict(opts["cfd"].get("flow") or opts["cfd"])
        flow.setdefault("units", "mm")
        flow["return_surface"] = False
        resp = cfd_refine.cfd_call(ctx["multipart"], "/solve", fields={"spec": json.dumps(flow)}, files={"stl": ("part.stl", eng.stl_bytes())}, timeout=cfd_refine.CFD_TIMEOUT_S)
        if resp.get("ok"):
            cs = resp["result"]["summary"]
            cfd = {"summary": {k: cs.get(k) for k in ("drag_n", "lift_n", "side_n", "Cd", "Cl", "cp_max", "cp_min", "p_max_pa", "converged", "iterations")},
                   "mesh": resp["result"]["mesh"], "warnings": resp["result"]["warnings"], "solver": flow.get("solver", "openfoam")}
            lim = opts["cfd"].get("max_drag_n")
            if lim is not None:
                ok = cs["drag_n"] <= float(lim)
                checks.append({"name": "drag", "pass": ok, "value": round(cs["drag_n"], 4), "limit": lim})
                if not ok:
                    hints.append(f"Drag {cs['drag_n']:.3g} N is above the limit {lim} N: thin or streamline the branches facing the flow.")
        else:
            cfd = {"error": f"[{resp.get('stage')}] {resp.get('reason')}"}
            checks.append({"name": "CFD ran", "pass": False, "value": cfd["error"]})
    out = {"ok": True, "passed": all(c["pass"] for c in checks), "checks": checks, "hints": hints, "spec": spec, "spec_hash": key, "skeleton_hash": sk.hash(), "name": spec.get("name"),
           "report": rep, "frame": frame_res, "sizing": {"applied": sized, "history": size_hist} if size_hist else None, "cfd": cfd,
           "mesh": {"stl_base64": base64.b64encode(eng.stl_bytes()).decode()}, "timings_s": {"total": round(time.time() - t0, 2), "build": round(time.time() - t1, 2)}}
    if opts.get("threemf", False):
        out["mesh"]["threemf_base64"] = base64.b64encode(eng.threemf_bytes()).decode()
    step = eng.interfaces_step_bytes()
    if step:
        out["interfaces_step_base64"] = base64.b64encode(step).decode()
    return _js(out)


# ------------------------------------------------------------------------------------------------ routes
def install(app, ctx):
    """ctx = common backend ctx (see apply_hook): JOB_STORE, MATERIALS, sanitize, max_jobs, job_id_var, progress, multipart, llm_text."""
    JOB_STORE, san = ctx["JOB_STORE"], ctx["sanitize"]
    ENGINES = OrderedDict()
    if os.environ.get("LOGE_FAKE_LLM") == "1":
        ctx = dict(ctx, llm_text=fake_architect)

    def start(background_tasks, label, coro_factory):
        running = [j for j, v in JOB_STORE.items() if v.get("status") == "running" and time.time() - v.get("created", 0) < 5400]
        if len(running) >= ctx["max_jobs"]:
            raise HTTPException(409, f"{len(running)} job(s) already running (job {running[0]}). Jobs run one at a time on this server.")
        job_id = str(uuid.uuid4())
        JOB_STORE[job_id] = {"status": "running", "created": time.time(), "filename": label[:80]}

        async def run_job():
            ctx["job_id_var"].set(job_id)
            try:
                JOB_STORE[job_id] = {"status": "complete", "result": await coro_factory(), "created": time.time()}
            except Exception as e:
                JOB_STORE[job_id] = {"status": "error", "error": f"{type(e).__name__}: {e}", "created": time.time()}
        background_tasks.add_task(run_job)
        return {"job_id": job_id, "status": "running", "message": "Started. Poll GET /job/{job_id}."}

    def parse(js, what):
        try:
            return json.loads(js) if js else {}
        except ValueError as e:
            raise HTTPException(400, f"{what} must be JSON: {e}")

    @app.post("/organic-generate-async")
    async def organic_generate(background_tasks: BackgroundTasks, prompt: str = Form(...), options: str = Form("{}")):
        opts = parse(options, "options")

        async def job():
            ctx["progress"](stage="the architect is designing the skeleton")
            try:
                spec = await ask_architect(ctx, prompt, "")
            except ValueError as e:
                return {"ok": False, "stage": "architect", "reason": str(e)}
            return await asyncio.to_thread(run_pipeline, ctx, spec, opts, ctx["progress"], ENGINES)
        return start(background_tasks, f"organic:{prompt[:40]}", job)

    @app.post("/organic-build-async")
    async def organic_build(background_tasks: BackgroundTasks, spec: str = Form(...), options: str = Form("{}")):
        sp, opts = parse(spec, "spec"), parse(options, "options")
        errs = validate_spec(sp)
        if errs:
            raise HTTPException(422, "invalid spec: " + "; ".join(errs[:5]))

        async def job():
            return await asyncio.to_thread(run_pipeline, ctx, sp, opts, ctx["progress"], ENGINES)
        return start(background_tasks, f"organic-build:{sp.get('name', '')}", job)

    @app.post("/organic-edit-async")
    async def organic_edit(background_tasks: BackgroundTasks, spec: str = Form(...), message: str = Form(""), ops: str = Form("[]"), options: str = Form("{}")):
        sp, opts, op_list = parse(spec, "spec"), parse(options, "options"), parse(ops, "ops")
        errs = validate_spec(sp)
        if errs:
            raise HTTPException(422, "invalid spec: " + "; ".join(errs[:5]))
        if not isinstance(op_list, list) or not all(isinstance(x, dict) for x in op_list):
            raise HTTPException(400, "ops must be a JSON list of operation objects")
        if not op_list and not message.strip():
            raise HTTPException(400, "send a message or ops")

        async def job():
            sk = S.Skeleton.from_dict(sp)
            how = "ops"
            o = op_list
            if not o:
                o = S.parse_command(message, sk)
                how = "rule"
                if o is None:
                    how = "model"
                    ask = (f"Convert the user's edit into a JSON list of skeleton operations. Nodes: {sorted(sk.nodes)}; branches: {sorted(sk.branches)}. Operations: "
                           '{"op":"scale_radius","branch":id,"factor":number} | {"op":"set_radius","branch":id,"r_a":n,"r_b":n} | {"op":"add_node","id":..,"pos":[x,y,z],"r":n} | '
                           '{"op":"add_branch","from":node,"to":node,"role":..,"r_a":n,"r_b":n} | {"op":"move_node","id":..,"delta":[x,y,z]} | {"op":"remove_branch","branch":id} | '
                           '{"op":"set_wall","branch":id,"wall":n} | {"op":"scale_all","factor":n,"role":optional}. Return ONLY the JSON list.\n\nUser edit: ' + message)
                    raw = await ctx["llm_text"]("You translate edits into skeleton operations.", [{"role": "user", "content": ask}], 800, 0.0)
                    o = parse_ops(raw)
                    if o is None:
                        return {"ok": False, "stage": "intent", "reason": "I could not turn that into skeleton edits. Name a branch or node (e.g. 'increase b1 radius by 15%')."}
            try:
                new, changed, removed, notes = S.apply_ops(sk, o)
            except S.SkeletonError as e:
                return {"ok": False, "stage": "edit", "reason": str(e)}
            except (KeyError, TypeError, ValueError) as e:               # an operation with a missing or malformed field
                return {"ok": False, "stage": "edit", "reason": f"an edit operation is incomplete or malformed ({type(e).__name__}: {e})"}
            new_spec = dict(sp, skeleton=new.to_dict())
            res = await asyncio.to_thread(run_pipeline, ctx, new_spec, opts, ctx["progress"], ENGINES, spec_key(sp))
            res.update({"edit": {"how": how, "ops": o, "notes": notes, "changed_branches": changed, "removed_branches": removed, "parent_spec_hash": spec_key(sp)}})
            return res
        return start(background_tasks, f"organic-edit:{message[:40]}", job)

    @app.post("/organic-grow")
    @san
    async def organic_grow(root: str = Form(...), attractors: str = Form(...), params: str = Form("{}")):
        r, a, p = parse(root, "root"), parse(attractors, "attractors"), parse(params, "params")
        try:
            spec, info = await asyncio.to_thread(lambda: G.grow(r, a, **{k: v for k, v in p.items() if k in ("step", "influence", "kill", "max_iter", "tip_radius", "exponent", "root_dir", "trunk", "seed")}))
        except ValueError as e:
            raise HTTPException(422, str(e))
        return {"ok": True, "skeleton": spec, "info": info}

    @app.get("/organic-selftest")
    @san
    async def organic_selftest():
        """Whole chain with a deterministic stand-in for the LLM: generate (size to the target safety factor) -> build -> check -> chat edit (local regeneration)."""
        tctx = dict(ctx, llm_text=fake_architect)
        engines = OrderedDict()
        nop = lambda **k: None
        spec = await ask_architect(tctx, "a Y bracket with a bearing seat", "")
        r1 = await asyncio.to_thread(run_pipeline, tctx, spec, {"size": True}, nop, engines)
        sk = S.Skeleton.from_dict(r1["spec"])
        ops = S.parse_command("increase the b2 radius by 15%", sk)
        new, changed, removed, notes = S.apply_ops(sk, ops)
        r2 = await asyncio.to_thread(run_pipeline, tctx, dict(r1["spec"], skeleton=new.to_dict()), {"size": False}, nop, engines, r1["spec_hash"])
        fr = r1["frame"]
        checks = {"architect_spec_valid": True, "sized_to_target": abs(fr["safety_factor"] - 2.5) < 0.3, "watertight": r1["report"]["watertight"] and r1["report"]["components"] == 1,
                  "interface_in_tolerance": all(c.get("ok") for c in r1["report"]["interfaces"]), "verdict_passes": r1["passed"],
                  "edit_regenerated_locally": r2["report"].get("regeneration", {}).get("mode") == "local", "edit_changed_only_b2": r2["report"]["regeneration"].get("changed_branches") == ["b2"] if r2["report"].get("regeneration", {}).get("mode") == "local" else False,
                  "edit_adds_material": r2["report"]["volume_mm3"] > r1["report"]["volume_mm3"]}
        return {"ok": all(checks.values()), "checks": checks, "safety_factor": fr["safety_factor"], "mass_g": r1["report"].get("mass_g"), "volume_mm3": [r1["report"]["volume_mm3"], r2["report"]["volume_mm3"]],
                "regeneration": r2["report"].get("regeneration"), "seconds": [r1["timings_s"]["total"], r2["timings_s"]["total"]]}
