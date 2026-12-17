"""Per-micro-part solver verification of a macro part, rolled up into one verdict.

A macro part (project_macro_parts: "Fuselage", "Wing assembly") owns micro parts (project_parts).  After the designs are generated, EVERY micro
part must be accounted for - nothing may pass silently because it has no test:

    PASS          designed, script ran, every required test passed (a part with no required list gets DEFAULT_REQUIRED and is flagged)
    FAIL          a required test failed, the quality gate failed, or a housed component does not fit
    ERROR         the script / solver crashed (message kept)
    NOT_TESTED    a designed part (printed / machined) that has no script yet: the macro cannot be verified without it
    NOT_TESTABLE  purchased / off-the-shelf / wiring: no FEM possible; an optional datasheet rating is checked against the load

Macro verdict: FAIL (any FAIL / ERROR) > INCOMPLETE (nothing failed but a part is NOT_TESTED, or a deferred test is still open) > PASS.

    POST /verify-macro-async    JSON body (or form field spec_json)  -> job; poll the existing GET /job/{id}
    GET  /verify-macro-selftest known-answer run of the roll-up with real FEM underneath

The part runner is injected (main.run_user_script_analysis), so the roll-up logic below is plain Python and unit-testable.
"""
import asyncio
import base64
import json
import os
import re
import time
import uuid

DEFAULT_REQUIRED = ["static_stress"]
MAX_PARTS = int(os.environ.get("MACRO_VERIFY_MAX_PARTS", "60"))
# measured on 2 vCPU: 4 micro parts 17.0 s sequential -> 11.1 s with 2 at a time; default: 2 on machines with >= 4 CPUs (Actions runners), else 1
PARALLEL = max(1, int(os.environ.get("MACRO_VERIFY_PARALLEL") or min(2, max(1, (os.cpu_count() or 2) // 2))))
PURCHASED_RE = re.compile(r"purchas|sourced|off[\s\-\u2010-\u2015]*the[\s\-\u2010-\u2015]*shelf|\bots\b|\bcots\b|aliexpress|\bbought\b|standard part|catalog", re.I)
WIRE_RE = re.compile(r"\bcut[, ]+(?:strip|and crimp)|solder|crimp|harness|wiring|cable", re.I)
DESIGNED_RE = re.compile(r"3\s*[-\u2010-\u2015]?\s*d[\s\-\u2010-\u2015]*print|fdm|sla\b|sls\b|cnc|mill|turn|laser|machin|cast|mould|mold|bent|sheet", re.I)


def classify_part(p):
    """designed | purchased | wire.  A script always means designed (it can be tested); otherwise the manufacturing method decides."""
    if (p.get("script") or "").strip():
        return "designed"
    m = str(p.get("manufacturing_method") or "")
    if PURCHASED_RE.search(m) and not re.search(r"3\s*[-\u2010-\u2015]?\s*d[\s\-\u2010-\u2015]*print|fdm", m, re.I):
        return "purchased"
    if WIRE_RE.search(m):
        return "wire"
    return "designed"


# ------------------------------------------------------------------------------------------------ material
# (regex on the lower-cased, punctuation-free text, key, exact).  exact=False: a generic family name that we map to the most common alloy - reported, never silent.
_ALIASES = [
    (r"\bpetg\b", "petg_plastic", True), (r"\bpla\b", "pla_plastic", True),
    (r"\b7075\b", "aluminum_7075", True), (r"\b6061\b", "aluminum_6061", True), (r"\balsi10(mg)?\b|\bslm alumin", "alsi10mg_slm", True),
    (r"\bti ?6al ?4v\b|\bti64\b|\bgrade 5 titanium\b", "titanium_6al4v", True), (r"\b4340\b", "steel_4340", True),
    (r"\binconel\b|\b718\b", "inconel_718", True), (r"\b316l?\b", "stainless_316l", True), (r"\baz31\b", "magnesium_az31", True),
    (r"\bcarbon ?fi(b|v)(re|er)\b|\bcfrp\b", "carbon_fiber_ud", False),
    (r"\bstainless\b", "stainless_316l", False), (r"\btitanium\b", "titanium_6al4v", False), (r"\bmagnesium\b", "magnesium_az31", False),
    (r"\balumin(i)?um\b|\bal\b", "aluminum_6061", False), (r"\bsteel\b", "steel_4340", False),
]


def resolve_material(raw, keys):
    """Free text from a design ('PLA', 'Al 6061-T6', 'aluminum_6061') -> (MATERIALS key, note).
    "auto"/empty -> ("auto", None): the backend picks.  Unknown -> (None, why).  A generic family name -> (key, note saying what it was read as)."""
    keys = set(keys or [])
    t = str(raw or "").strip()
    if not t or t.lower() == "auto":
        return "auto", None
    k = re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")
    if k in keys:
        return k, None
    s = " " + re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() + " "
    for pat, key, exact in _ALIASES:
        if re.search(pat, s) and (not keys or key in keys):
            return key, (None if exact else f"material {t!r} is a generic name, read as {key}; give the alloy / grade if it matters")
    return None, f"material {t!r} is not in the strength database (known: {', '.join(sorted(keys)) or 'none'}); pick one of them"


# ------------------------------------------------------------------------------------------------ default test plan
AXES = "xyz"


def parse_dir(force_dir):
    """'z' | '-z' | '+x' | 'x' -> (axis letter, sign)."""
    s = str(force_dir or "z").strip().lower().replace(" ", "")
    sign = -1 if s.startswith("-") else 1
    ax = s.lstrip("+-")[-1:]
    return (ax if ax in AXES else "z"), sign


def default_plan_candidates(extents, force_n, force_dir, required, min_sf):
    """Test plans for a part that has none, best first: clamp the largest end face at the MIN end of a long axis, put force_n along force_dir on the
    face at the MAX end (the same convention as the legacy fixed load case).  An ASSUMPTION, flagged as such in the report - not the real mounting.
    Only the test types in `required` are built; thermal tests need stated temperatures and are never invented.  -> [(plan, assumption_text)]"""
    mag = abs(float(force_n))
    fax, fsign = parse_dir(force_dir)
    if float(force_n) < 0:
        fsign = -fsign
    fdir = ("+" if fsign > 0 else "-") + fax
    out = []
    for ai in sorted(range(3), key=lambda i: -extents[i])[:3]:
        A = AXES[ai]
        cons = [{"id": "fixed_end", "type": "fixed", "faces": {"shape": "plane", "at": f"min_{A}", "normal": f"-{A}", "pick": "largest"}}]
        loads = [{"id": "applied", "type": "force", "faces": {"shape": "plane", "at": f"max_{A}", "normal": f"+{A}", "pick": "largest"}, "force_n": mag, "direction": fdir}]
        why = f"ASSUMED load case (the part came without a test plan): held at its min-{A} end face, {mag:g} N along {fdir} on its max-{A} end face."
        tests = []
        if "static_stress" in required:
            tests.append({"id": "default_static", "type": "static_stress", "rationale": why, "constraints": cons, "loads": loads, "criteria": {"min_safety_factor": float(min_sf)}})
        if "buckling" in required and fax == A and fsign < 0:             # slender member pushed toward its held end = compression
            tests.append({"id": "default_buckling", "type": "buckling", "rationale": why, "constraints": cons, "loads": loads})
        if tests:
            out.append(({"version": 1, "tests": tests}, why))
    return out


def bbox_extents(shape):
    bb = shape.bounding_box() if callable(getattr(shape, "bounding_box", None)) else shape.bounding_box
    return tuple(float(getattr(bb.max, a) - getattr(bb.min, a)) for a in ("X", "Y", "Z"))


async def prepare_part(p, th, policy, env):
    """Everything a micro part needs before the pipeline runs: the material as a database key and a test plan.
    env: materials (dict), execute (script -> (shape, err)), run_plan_tests (async, dry_run).  Returns a dict:
    material_requested / material_used / material_warning, plan_json, plan_source (supplied | embedded in script | default-assumed | none), assumption, skip (reason or None)."""
    prep = {"material_requested": p.get("material"), "material_used": None, "material_warning": None, "plan_json": None, "plan_source": "none", "assumption": None, "plan_note": None, "skip": None}
    mats = env.get("materials") or {}
    key, note = resolve_material(p.get("material"), mats)
    if key is None:
        if policy.get("unknown_material") == "auto":
            key, note = "auto", f"material {p.get('material')!r} is not in the strength database - the backend guessed one from the geometry"
        else:
            prep["skip"] = note
            return prep
    prep["material_used"], prep["material_warning"] = key, note
    sup = p.get("test_plan")
    if isinstance(sup, (dict, list)):
        prep.update(plan_json=json.dumps(sup), plan_source="supplied")
    elif isinstance(sup, str) and sup.strip():
        prep.update(plan_json=sup, plan_source="supplied")
    elif "TEST_PLAN" in (p.get("script") or ""):
        prep["plan_source"] = "embedded in script"
    elif policy.get("default_plan") == "require_plan":
        prep["skip"] = "no test plan: this verification requires one (policy default_plan=require_plan); generate a test plan with the design"
    elif env.get("execute") and env.get("run_plan_tests"):
        obj, err = await asyncio.to_thread(env["execute"], p["script"])
        if err or obj is None:
            prep["plan_note"] = f"default plan skipped: {str(err)[:200]}"
        else:
            try:
                ext = bbox_extents(obj)
                tried = []
                for plan, why in default_plan_candidates(ext, p.get("force_n") if p.get("force_n") is not None else 1000.0, p.get("force_dir") or "z", p["required_effective"], th["min_safety_factor"]):
                    chk = await env["run_plan_tests"](obj, plan, dry_run=True)
                    if chk.get("overall") == "RESOLVED":
                        prep.update(plan_json=json.dumps(plan), plan_source="default-assumed", assumption=why)
                        break
                    tried.append(chk.get("error") or next((r.get("error") for r in chk.get("results", []) if r.get("error")), "selectors did not resolve"))
                else:
                    prep["plan_note"] = "no default load case fits this geometry: " + ("; ".join(dict.fromkeys(tried))[:300] or "no testable required type (thermal tests need stated temperatures)")
            except Exception as e:
                prep["plan_note"] = f"default plan failed: {type(e).__name__}: {str(e)[:200]}"
    return prep


def normalize_spec(spec, parse_required):
    """Validate the request and fill defaults.  Raises ValueError with a readable message."""
    if not isinstance(spec, dict):
        raise ValueError("spec must be a JSON object")
    parts = spec.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("spec.parts must be a non-empty list of micro parts")
    if len(parts) > MAX_PARTS:
        raise ValueError(f"{len(parts)} micro parts exceed the limit of {MAX_PARTS} (MACRO_VERIFY_MAX_PARTS)")
    policy = dict({"default_required": DEFAULT_REQUIRED, "deferred": "incomplete", "purchased": "ignore", "default_plan": "assume", "unknown_material": "not_tested"}, **(spec.get("policy") or {}))
    out, seen = [], set()
    for i, p in enumerate(parts):
        if not isinstance(p, dict):
            raise ValueError(f"parts[{i}] must be an object")
        name = str(p.get("part_name") or p.get("name") or "").strip()
        if not name:
            raise ValueError(f"parts[{i}] has no part_name")
        pid = str(p.get("part_id") or p.get("id") or f"p{i + 1}")
        if pid in seen:
            raise ValueError(f"duplicate part_id {pid!r}")
        seen.add(pid)
        q = dict(p, part_id=pid, part_name=name)
        q["script"] = p.get("script") if p.get("script") is not None else p.get("cad_script")
        raw_req = p.get("required_tests")
        eff = parse_required(raw_req)
        q["required_effective"], q["required_defaulted"] = (eff, False) if eff else (list(policy["default_required"]), True)
        q["deferred_tests"] = [d for d in (p.get("deferred_tests") or []) if d]
        q["class"] = classify_part(q)
        out.append(q)
    return {"macro_name": str(spec.get("macro_name") or spec.get("name") or "macro part"), "macro_id": spec.get("macro_id"), "parts": out, "policy": policy,
            "thresholds": dict({"min_health_score": 75.0, "max_critical_violations": 0, "max_high_violations": 2, "min_safety_factor": 1.0}, **(spec.get("thresholds") or {})),
            "include_stl": bool(spec.get("include_stl", False))}


# ------------------------------------------------------------------------------------------------ one micro part
_TEST_KEYS = ("test_id", "type", "status", "label", "solver", "material", "safety_factor", "min_safety_factor", "von_mises_mpa", "deflection_mm", "reason", "note", "error")


def _flat_test(t):
    """One test_plan_results entry -> flat record (metrics lifted out; solver kept so we can prove the FEM really ran)."""
    m = t.get("metrics") or {}
    o = {k: t.get(k) for k in ("test_id", "type", "status", "solver", "material", "reason", "error") if t.get(k) is not None}
    for src, dst in (("safety_factor", "safety_factor"), ("von_mises_mpa", "von_mises_mpa"), ("max_deflection_mm", "deflection_mm"), ("buckling_factor", "buckling_factor")):
        if isinstance(m.get(src), (int, float)):
            o[dst] = m[src]
    bad = [r for r in (t.get("criteria") or []) if isinstance(r, dict) and not r.get("pass")]
    if bad:
        o["criteria_failed"] = [f"{r.get('name')} {r.get('actual')} (needs {r.get('required')})" for r in bad]
    if t.get("warnings"):
        o["warnings"] = list(t["warnings"])[:3]
    return o


def summarize_result(part, res):
    """Backend result of run_user_script_analysis -> a compact, uniform record for one micro part."""
    res = res or {}
    ref = res.get("refinement") or {}
    fea = res.get("analytical_fea") or {}
    tpr = (res.get("test_plan_results") or {})
    tests = [_flat_test(t) for t in (tpr.get("results") or []) if isinstance(t, dict)]
    real = sorted({t["solver"] for t in tests if t.get("solver") and t.get("status") in ("PASS", "FAIL")})
    sfs = [t["safety_factor"] for t in tests if isinstance(t.get("safety_factor"), (int, float))]
    if isinstance(fea.get("safety_factor"), (int, float)):
        sfs.append(fea["safety_factor"])
    passed = bool(ref.get("passed_quality_gate"))
    reasons = list(ref.get("final_reasons") or [])
    for k in ("execution_error", "analysis_error"):
        if res.get(k):
            reasons.append(f"{k}: {str(res[k])[:300]}")
    req_status = res.get("required_tests_status") or {}
    bad = {t: s for t, s in req_status.items() if s.get("status") in ("FAIL", "NOT_RUN", "NOT_PLANNED")}
    gi = res.get("geometry_inspection") or {}
    generic = [t for t, s in req_status.items() if s.get("status") == "GENERIC"]
    pdiag = res.get("test_plan_diag") or {}
    return {"passed_gate": passed, "reasons": reasons, "required_tests_status": req_status, "required_problems": bad, "tests": tests,
            "real_solvers": real, "generic_only": generic, "plan_diag": ({k: pdiag[k] for k in ("source", "error", "skipped_not_required") if pdiag.get(k)} or None),
            "min_safety_factor": min(sfs) if sfs else None, "von_mises_mpa": (fea.get("stress") or {}).get("von_mises_mpa"), "deflection_mm": fea.get("deflection_mm"),
            "solver": fea.get("method") or res.get("fea_method"), "health_score": res.get("health_score"),
            "geometry": {k: gi.get(k) for k in ("volume_mm3", "bbox_mm", "is_watertight", "solid_count", "issues") if gi.get(k) is not None}}


def rating_check(part):
    """Purchased part with a datasheet rating {"max_force_n": x, "max_temp_c": y}: compare with the load / temperature it will see."""
    r = part.get("datasheet_rating") or part.get("rating")
    if not isinstance(r, dict) or not r:
        return None
    probs = []
    f, fmax = part.get("force_n"), r.get("max_force_n")
    if isinstance(f, (int, float)) and isinstance(fmax, (int, float)) and abs(f) > fmax:
        probs.append(f"load {abs(f):g} N exceeds the rated {fmax:g} N")
    t, tmax = part.get("operating_temp_c"), r.get("max_temp_c")
    if isinstance(t, (int, float)) and isinstance(tmax, (int, float)) and t > tmax:
        probs.append(f"operating temperature {t:g} C exceeds the rated {tmax:g} C")
    return {"ok": not probs, "problems": probs, "rating": r}


def part_record(part, summary=None, error=None, fit=None, seconds=None, prep=None):
    cls = part["class"]
    prep = prep or {}
    rec = {"part_id": part["part_id"], "part_name": part["part_name"], "class": cls, "material": part.get("material"),
           "material_used": prep.get("material_used"), "material_warning": prep.get("material_warning"),
           "plan_source": prep.get("plan_source"), "assumed_load_case": prep.get("assumption"), "real_solver": False,
           "manufacturing_method": part.get("manufacturing_method"), "required_tests": part["required_effective"], "required_defaulted": part["required_defaulted"],
           "deferred_open": [d if isinstance(d, str) else (d.get("type") or d.get("name") or json.dumps(d)[:80]) for d in part["deferred_tests"]],
           "reasons": [], "seconds": seconds}
    if cls != "designed":
        chk = rating_check(part)
        rec.update(status="NOT_TESTABLE", reasons=[f"{'purchased / off-the-shelf' if cls == 'purchased' else 'wiring'} part: no FEM; check it against its datasheet"])
        if chk:
            rec["datasheet_check"] = chk
            if not chk["ok"]:
                rec.update(status="FAIL", reasons=chk["problems"])
        return rec
    if prep.get("skip"):
        rec.update(status="NOT_TESTED", reasons=[prep["skip"]])
        return rec
    if error:
        rec.update(status="ERROR", reasons=[error])
        return rec
    if summary is None:
        rec.update(status="NOT_TESTED", reasons=["designed part has no script yet - generate its design before the macro part can be verified"])
        return rec
    rec.update({k: summary[k] for k in ("tests", "required_tests_status", "min_safety_factor", "von_mises_mpa", "deflection_mm", "solver", "health_score", "geometry")})
    ok = summary["passed_gate"] and not summary["required_problems"]
    reasons = list(summary["reasons"])
    for t, s in summary["required_problems"].items():
        m = f"required test '{t}' is {s.get('status')}"
        if m not in " ".join(reasons):
            reasons.append(m)
    if fit is not None:
        rec["housed_components"] = fit
        if not fit.get("ok"):
            ok = False
            reasons.append(fit.get("reason") or "a housed component does not fit")
    rec["real_solver"] = bool(summary.get("real_solvers"))
    rec["solvers"] = summary.get("real_solvers")
    if ok and not rec["real_solver"]:                   # the quality gate passed on generic analytics only: that is not a solver verification
        why = ((summary.get("plan_diag") or {}).get("error") or prep.get("plan_note")
               or "no test plan, so no FEM case ran - only the generic analytical estimate")
        rec.update(status="NOT_TESTED", reasons=[f"not verified by the solver: {why}. Give this part a test_plan."])
        return rec
    rec["status"] = "PASS" if ok else "FAIL"
    rec["reasons"] = reasons if not ok else []
    return rec


# ------------------------------------------------------------------------------------------------ roll-up
def rollup(records, policy=None):
    policy = policy or {}
    by = lambda s: [r for r in records if r["status"] == s]
    n = len(records)
    fail, err, nt = by("FAIL"), by("ERROR"), by("NOT_TESTED")
    deferred = [r for r in records if r.get("deferred_open")]
    blocking = [{"part": r["part_name"], "status": r["status"], "why": (r["reasons"] or [r["status"]])[0]} for r in fail + err]
    incomplete = [{"part": r["part_name"], "status": r["status"], "why": (r["reasons"] or [r["status"]])[0]} for r in nt]
    incomplete += [{"part": r["part_name"], "status": "DEFERRED", "why": f"deferred test(s) still open: {', '.join(r['deferred_open'])}"} for r in deferred
                   if policy.get("deferred", "incomplete") != "ignore"]
    if policy.get("purchased") == "strict":
        incomplete += [{"part": r["part_name"], "status": "NOT_TESTABLE", "why": r["reasons"][0]} for r in by("NOT_TESTABLE") if "datasheet_check" not in r]
    verdict = "FAIL" if blocking else ("INCOMPLETE" if incomplete else "PASS")
    sf = [(r["min_safety_factor"], r["part_name"]) for r in records if isinstance(r.get("min_safety_factor"), (int, float))]
    matrix = {r["part_name"]: {t: (s.get("status") if isinstance(s, dict) else s) for t, s in (r.get("required_tests_status") or {}).items()} for r in records if r.get("required_tests_status")}
    designed = [r for r in records if r["class"] == "designed"]
    return {"verdict": verdict, "blocking": blocking, "incomplete": incomplete,
            "coverage": {"parts": n, "designed": len(designed), "tested": len([r for r in designed if r["status"] in ("PASS", "FAIL")]), "passed": len(by("PASS")), "failed": len(fail),
                         "errors": len(err), "not_tested": len(nt), "solver_verified": len([r for r in designed if r.get("real_solver")]),
                         "assumed_load_case": len([r for r in designed if r.get("plan_source") == "default-assumed"]), "not_testable": len(by("NOT_TESTABLE")), "required_defaulted": len([r for r in designed if r["required_defaulted"]]),
                         "deferred_open": len(deferred)},
            "weakest_part": ({"part": min(sf)[1], "min_safety_factor": min(sf)[0]} if sf else None), "required_tests_matrix": matrix}


def next_actions(records):
    out = []
    for r in records:
        if r["status"] == "FAIL":
            sf = r.get("min_safety_factor")
            out.append(f"{r['part_name']}: " + (r["reasons"][0] if r["reasons"] else "failed") + (f" (lowest safety factor {sf:.2f})" if isinstance(sf, (int, float)) else ""))
        elif r["status"] == "ERROR":
            out.append(f"{r['part_name']}: fix the script / solver error - {r['reasons'][0][:160]}")
        elif r["status"] == "NOT_TESTED":
            out.append(f"{r['part_name']}: generate the design, then re-run the verification")
    return out


# ------------------------------------------------------------------------------------------------ housed components
def check_housed_components(stl_bytes, components):
    """Do the components fit into the largest cavity of the generated part?  Uses assembly.analyze_internal_space + pack_components."""
    import io
    import numpy as np
    import trimesh
    import assembly as A
    items = []
    for c in components or []:
        dims = c.get("dims_mm") or c.get("dims") or (A.parse_dims_mm(c.get("size") or c.get("dimensions") or "") if (c.get("size") or c.get("dimensions")) else None)
        if not dims:
            continue
        items.append({"name": c.get("name", "component"), "dims": tuple(float(v) for v in dims), "qty": int(c.get("qty", 1) or 1)})
    if not items:
        return {"ok": True, "note": "no housed component has known dimensions", "checked": 0}
    mesh = trimesh.load(io.BytesIO(stl_bytes), file_type="stl", force="mesh")
    cav = A.analyze_internal_space(np.asarray(mesh.triangles, float))
    spaces = [c for c in cav["cavities"] if c.get("role") == "space"]
    if not spaces:
        return {"ok": False, "reason": "no internal space found for the housed components: " + ", ".join(i["name"] for i in items), "checked": len(items), "cavities": 0}
    best = None
    for c in spaces:
        pk = A.pack_components(items, c["inscribed"]["size"])
        if best is None or len(pk["unplaced"]) < len(best[1]["unplaced"]):
            best = (c, pk)
    c, pk = best
    if pk["fits"]:
        return {"ok": True, "checked": len(items), "cavity": c["id"], "cavity_size_mm": c["inscribed"]["size"], "accuracy": cav["accuracy_note"]}
    names = ", ".join(sorted({f"{u['name']}" for u in pk["unplaced"]}))
    return {"ok": False, "checked": len(items), "cavity": c["id"], "cavity_size_mm": c["inscribed"]["size"], "unplaced": pk["unplaced"],
            "reason": f"housed component(s) do not fit the largest cavity {c['inscribed']['size']} mm: {names}", "accuracy": cav["accuracy_note"]}


# ------------------------------------------------------------------------------------------------ orchestration
async def verify_macro(spec, run_part, progress=None, include_stl=False, prepare=None):
    """spec: normalized.  prepare(part, thresholds, policy) -> prep dict (material key, test plan, skip reason; see prepare_part).
    run_part(part, thresholds, required, prep) -> backend result dict (raises on failure).  Every micro part yields a record."""
    t0 = time.time()
    parts, th, policy = spec["parts"], spec["thresholds"], spec["policy"]
    total = len(parts)
    sem = asyncio.Semaphore(PARALLEL)
    records, stls, done = [None] * total, {}, [0]

    async def one(i, p):
        t1 = time.time()
        if p["class"] != "designed" or not (p.get("script") or "").strip():
            records[i] = part_record(p)
        else:
            async with sem:
                if progress:
                    progress(macro_stage=f"part {done[0] + 1}/{total}: {p['part_name']}")
                prep, res = {}, None
                try:
                    prep = (await prepare(p, th, policy)) if prepare else {}
                    if not prep.get("skip"):
                        res = await run_part(p, th, p["required_effective"], prep)
                except Exception as e:                                          # incl. HTTPException (detail) from the pipeline
                    msg = getattr(e, "detail", None) or f"{type(e).__name__}: {e}"
                    records[i] = part_record(p, error=str(msg)[:600], seconds=round(time.time() - t1, 1), prep=prep)
                else:
                    if res is None:                                             # skipped on purpose (unknown material, plan required): say why, run nothing
                        records[i] = part_record(p, prep=prep, seconds=round(time.time() - t1, 1))
                    else:
                        fit, b64 = None, res.get("generated_stl_base64")
                        if p.get("housed_components") and b64:
                            try:
                                fit = await asyncio.to_thread(check_housed_components, base64.b64decode(b64), p["housed_components"])
                            except Exception as e:
                                fit = {"ok": False, "reason": f"component fit check failed: {type(e).__name__}: {e}"}
                        records[i] = part_record(p, summary=summarize_result(p, res), fit=fit, seconds=round(time.time() - t1, 1), prep=prep)
                        if include_stl and b64:
                            stls[p["part_id"]] = b64
                        res.clear()                                             # drop the big result (STL, report) before the next part
        done[0] += 1
        if progress:
            progress(macro_done=done[0], macro_total=total)

    await asyncio.gather(*[one(i, p) for i, p in enumerate(parts)])
    roll = rollup(records, policy)
    out = {"ok": True, "macro_name": spec["macro_name"], "macro_id": spec.get("macro_id"), **roll, "parts": records, "next_actions": next_actions(records),
           "policy": policy, "thresholds": th, "seconds": round(time.time() - t0, 1)}
    if stls:
        out["stl_base64_by_part"] = stls
    return out


# ------------------------------------------------------------------------------------------------ HTTP
_SELFTEST_BLOCK = (
    "from build123d import *\n"
    "with BuildPart() as p:\n"
    "    Box(60, 30, 12)\n"
    "    with Locations((0, 0, 6)):\n"
    "        CounterBoreHole(radius=2.0, counter_bore_radius=3.5, counter_bore_depth=2.0, depth=12)\n"
    "result = p.part\n")
_SELFTEST_TAB = (
    "from build123d import *\n"
    "with BuildPart() as p:\n"
    "    Box(30, 20, 3)\n"
    "result = p.part\n")


def selftest_spec():
    return {"macro_name": "roll-up self-test", "thresholds": {"min_safety_factor": 1.5}, "parts": [
        {"part_id": "block", "part_name": "Stout block", "script": _SELFTEST_BLOCK, "material": "aluminum_6061", "force_n": 200, "force_dir": "-z", "manufacturing_method": "CNC milling", "required_tests": ["static_stress"]},
        {"part_id": "tab", "part_name": "Overloaded plastic tab", "script": _SELFTEST_TAB, "material": "PLA", "force_n": 150, "force_dir": "-z", "manufacturing_method": "FDM 3D print", "required_tests": ["static_stress"]},
        {"part_id": "bearing", "part_name": "Bearing 608", "manufacturing_method": "Purchased", "force_n": 50, "datasheet_rating": {"max_force_n": 30}},
        {"part_id": "bracket", "part_name": "Bracket (design missing)", "manufacturing_method": "3D printed"},
    ]}


def install(app, ctx):
    from fastapi import BackgroundTasks, HTTPException, Request
    JOB_STORE, san = ctx["JOB_STORE"], ctx["sanitize"]
    run_user_script_analysis, parse_required = ctx["run_user_script_analysis"], ctx["parse_required_tests"]

    env = {"materials": ctx.get("materials"), "execute": ctx.get("execute_cad_script"), "run_plan_tests": ctx.get("run_plan_tests")}

    async def prepare(p, th, policy):
        return await prepare_part(p, th, policy, env)

    async def run_part(p, th, required, prep):
        plan_json = prep.get("plan_json")
        if plan_json is None and isinstance(p.get("test_plan"), (dict, list)):
            plan_json = json.dumps(p["test_plan"])
        res = await run_user_script_analysis(
            script=p["script"], prompt=p.get("prompt") or f"Verify micro part {p['part_name']}", part_name=p["part_name"], material=prep.get("material_used") or p.get("material") or "auto",
            force_n=float(p.get("force_n") if p.get("force_n") is not None else 1000.0), force_dir=p.get("force_dir") or "z",
            operating_temp_c=float(p.get("operating_temp_c") if p.get("operating_temp_c") is not None else 25.0), surface_finish=p.get("surface_finish") or "machined",
            reliability=float(p.get("reliability") or 0.99), project_description=p.get("purpose"), min_health_score=th["min_health_score"],
            max_critical_violations=int(th["max_critical_violations"]), max_high_violations=int(th["max_high_violations"]), min_safety_factor=float(th["min_safety_factor"]),
            run_topology=False, test_plan_json=plan_json, required_tests=required)
        return res

    def start(background_tasks, label, spec):
        running = [j for j, v in JOB_STORE.items() if v.get("status") == "running" and time.time() - v.get("created", 0) < 5400]
        if len(running) >= ctx["max_jobs"]:
            raise HTTPException(409, f"{len(running)} job(s) already running (job {running[0]}). Wait for it, or POST /job/{running[0]}/cancel.")
        job_id = str(uuid.uuid4())
        JOB_STORE[job_id] = {"status": "running", "created": time.time(), "filename": label[:80]}

        async def run_job():
            ctx["job_id_var"].set(job_id)
            try:
                JOB_STORE[job_id] = {"status": "complete", "result": await verify_macro(spec, run_part, ctx["progress"], spec["include_stl"], prepare), "created": time.time()}
            except Exception as e:
                JOB_STORE[job_id] = {"status": "error", "error": f"{type(e).__name__}: {e}", "created": time.time()}
        background_tasks.add_task(run_job)
        return {"job_id": job_id, "status": "running", "message": "Verification started. Poll GET /job/{job_id}.", "parts": len(spec["parts"])}

    @app.post("/verify-macro-async")
    @san
    async def verify_macro_async(request: Request, background_tasks: BackgroundTasks):
        ct = request.headers.get("content-type", "")
        try:
            raw = (await request.json()) if "json" in ct else json.loads((await request.form()).get("spec_json") or "{}")
            spec = normalize_spec(raw, parse_required)
        except (ValueError, json.JSONDecodeError) as e:
            raise HTTPException(422, f"bad verification spec: {e}")
        return start(background_tasks, f"verify {spec['macro_name']}", spec)

    @app.get("/verify-macro-selftest")
    @san
    async def verify_macro_selftest():
        """Real pipeline, known verdicts: the block passes, the overloaded plastic tab fails, the over-rated bearing fails its datasheet check,
        the missing design is NOT_TESTED -> macro FAIL with exact coverage numbers."""
        spec = normalize_spec(selftest_spec(), parse_required)
        rep = await verify_macro(spec, run_part, prepare=prepare)
        st = {r["part_id"]: r["status"] for r in rep["parts"]}
        want = {"block": "PASS", "tab": "FAIL", "bearing": "FAIL", "bracket": "NOT_TESTED"}
        cov = rep["coverage"]
        tab = next(r for r in rep["parts"] if r["part_id"] == "tab")
        block = next(r for r in rep["parts"] if r["part_id"] == "block")
        sf_ok = isinstance(tab.get("min_safety_factor"), (int, float)) and tab["min_safety_factor"] < 1.0      # it fails for the right reason: stress, not a heuristic
        solver_ok = bool(tab.get("real_solver") and block.get("real_solver")) and tab.get("material_used") == "pla_plastic" and tab.get("plan_source") == "default-assumed"
        ok = st == want and rep["verdict"] == "FAIL" and cov["parts"] == 4 and cov["not_tested"] == 1 and cov["tested"] == 2 and sf_ok and solver_ok
        return {"ok": ok, "verdict": rep["verdict"], "statuses": st, "expected": want, "tab_safety_factor": tab.get("min_safety_factor"), "block_safety_factor": block.get("min_safety_factor"),
                "solver_ok": solver_ok, "solvers": {r["part_id"]: r.get("solvers") for r in rep["parts"] if r.get("solvers")}, "tab_material": tab.get("material_used"),
                "coverage": cov, "blocking": rep["blocking"], "seconds": rep["seconds"]}
