"""macro_verify.py - per-micro-part verification of a macro part.

Pure tests (material resolver, default load case, record / roll-up logic, preparation with a fake CAD kernel) always run.
The end-to-end test talks to a RUNNING backend with the Code_Aster solver service behind it: set LUMEXA_BACKEND_URL (e.g. http://127.0.0.1:8001);
it skips itself otherwise.  Run: python -m pytest tests/test_macro_verify.py
"""
import asyncio
import json
import os
import sys
import time
import urllib.request

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import macro_verify as MV  # noqa: E402

KEYS = {"aluminum_6061", "aluminum_7075", "alsi10mg_slm", "titanium_6al4v", "steel_4340", "inconel_718", "carbon_fiber_ud", "pla_plastic", "petg_plastic",
        "stainless_316l", "magnesium_az31"}
PARSE = lambda raw: [x for x in (raw or []) if x in ("static_stress", "buckling", "thermal_stress")]   # noqa: E731
TH = {"min_health_score": 75.0, "max_critical_violations": 0, "max_high_violations": 2, "min_safety_factor": 1.5}
POLICY = {"default_plan": "assume", "unknown_material": "not_tested"}


# ------------------------------------------------------------------------------------------------ material
@pytest.mark.parametrize("raw,key,warn", [
    ("PLA", "pla_plastic", False), ("pla", "pla_plastic", False), ("PETG", "petg_plastic", False),
    ("aluminum_6061", "aluminum_6061", False), ("Al 6061-T6", "aluminum_6061", False), ("7075-T651", "aluminum_7075", False),
    ("Ti-6Al-4V", "titanium_6al4v", False), ("Inconel 718", "inconel_718", False), ("316L stainless", "stainless_316l", False),
    ("AlSi10Mg (SLM)", "alsi10mg_slm", False), ("AZ31", "magnesium_az31", False), ("4340 steel", "steel_4340", False),
    ("aluminium", "aluminum_6061", True), ("steel", "steel_4340", True), ("stainless steel", "stainless_316l", True),
])
def test_material_resolution(raw, key, warn):
    k, note = MV.resolve_material(raw, KEYS)
    assert k == key
    assert bool(note) is warn                       # a generic family name is mapped, but never silently


def test_material_auto_and_unknown():
    assert MV.resolve_material("", KEYS) == ("auto", None)
    assert MV.resolve_material(None, KEYS) == ("auto", None)
    assert MV.resolve_material("auto", KEYS) == ("auto", None)
    k, note = MV.resolve_material("unobtainium", KEYS)
    assert k is None and "unobtainium" in note and "pla_plastic" in note
    assert MV.resolve_material("ABS", KEYS)[0] is None          # not in the database: must not become aluminium


def test_pla_is_not_a_key_but_resolves():
    assert "pla" not in KEYS and MV.resolve_material("pla", KEYS)[0] in KEYS


# ------------------------------------------------------------------------------------------------ default load case
def test_parse_dir():
    assert MV.parse_dir("z") == ("z", 1) and MV.parse_dir("-z") == ("z", -1) and MV.parse_dir("+X") == ("x", 1) and MV.parse_dir(None) == ("z", 1)
    assert MV.parse_dir("garbage")[0] == "z"


def test_default_plan_clamps_min_end_loads_max_end():
    cands = MV.default_plan_candidates((80, 20, 3), 150, "-z", ["static_stress"], 1.5)
    plan, why = cands[0]
    t = plan["tests"][0]
    assert t["type"] == "static_stress" and "ASSUMED" in why
    assert t["constraints"][0]["faces"]["at"] == "min_x" and t["loads"][0]["faces"]["at"] == "max_x"      # longest axis first
    assert t["loads"][0]["direction"] == "-z" and t["loads"][0]["force_n"] == 150
    assert t["criteria"]["min_safety_factor"] == 1.5
    assert [c[0]["tests"][0]["constraints"][0]["faces"]["at"] for c in cands] == ["min_x", "min_y", "min_z"]
    assert not any("bolt" in t["rationale"].lower() or "screw" in t["rationale"].lower() for c in cands for t in c[0]["tests"])   # would trip the bolt-intent check


def test_default_plan_negative_force_flips_direction():
    t = MV.default_plan_candidates((10, 10, 50), -40, "z", ["static_stress"], 1.0)[0][0]["tests"][0]
    assert t["loads"][0]["direction"] == "-z" and t["loads"][0]["force_n"] == 40


def test_default_plan_buckling_only_when_compressive_along_the_long_axis():
    comp = MV.default_plan_candidates((10, 10, 200), 100, "-z", ["static_stress", "buckling"], 2.0)[0][0]["tests"]
    assert [t["type"] for t in comp] == ["static_stress", "buckling"]
    tens = MV.default_plan_candidates((10, 10, 200), 100, "+z", ["static_stress", "buckling"], 2.0)[0][0]["tests"]
    assert [t["type"] for t in tens] == ["static_stress"]                              # pulling a column cannot buckle it
    side = MV.default_plan_candidates((10, 10, 200), 100, "-x", ["buckling"], 2.0)
    assert side == [] or all(t["type"] != "buckling" or t["loads"][0]["direction"] == "-" + ax for c in side for t in c[0]["tests"] for ax in "x")


def test_default_plan_never_invents_thermal_tests():
    assert MV.default_plan_candidates((50, 20, 5), 10, "-z", ["thermal_stress"], 2.0) == []


def test_default_plan_only_builds_required_types():
    t = MV.default_plan_candidates((50, 20, 5), 10, "-z", ["buckling"], 2.0)
    assert all(x["type"] == "buckling" for c in t for x in c[0]["tests"])


# ------------------------------------------------------------------------------------------------ spec
def test_normalize_spec_rules():
    with pytest.raises(ValueError):
        MV.normalize_spec({"parts": []}, PARSE)
    with pytest.raises(ValueError):
        MV.normalize_spec({"parts": [{"part_name": "a"}, {"part_name": "b", "part_id": "p1"}]}, PARSE)      # p1 is a's generated id
    with pytest.raises(ValueError):
        MV.normalize_spec({"parts": [{"script": "x"}]}, PARSE)
    n = MV.normalize_spec({"name": "wing", "parts": [{"part_name": "rib", "script": "result=1", "required_tests": ["buckling"]}, {"part_name": "pin"}]}, PARSE)
    assert n["macro_name"] == "wing" and n["policy"]["default_plan"] == "assume" and n["policy"]["unknown_material"] == "not_tested"
    rib, pin = n["parts"]
    assert rib["required_effective"] == ["buckling"] and not rib["required_defaulted"]
    assert pin["required_effective"] == ["static_stress"] and pin["required_defaulted"]


def test_classify_part():
    c = lambda **k: MV.classify_part(k)       # noqa: E731
    assert c(script="result=1", manufacturing_method="Purchased") == "designed"       # a script always means it can be tested
    assert c(manufacturing_method="Purchased off-the-shelf") == "purchased"
    assert c(manufacturing_method="Cut, strip and crimp harness") == "wire"
    assert c(manufacturing_method="FDM 3D print") == "designed" and c(manufacturing_method="3D-printed from purchased PLA") == "designed"


# ------------------------------------------------------------------------------------------------ records
def _part(**k):
    return dict({"part_id": "p", "part_name": "P", "class": "designed", "required_effective": ["static_stress"], "required_defaulted": False, "deferred_tests": [], "script": "x"}, **k)


def _summary(**k):
    return dict({"passed_gate": True, "reasons": [], "required_tests_status": {"static_stress": {"status": "PASS"}}, "required_problems": {}, "tests": [], "min_safety_factor": 3.0,
                 "von_mises_mpa": 10, "deflection_mm": 0.1, "solver": "test_plan_code_aster", "health_score": {"score": 90}, "geometry": {}, "real_solvers": ["code_aster"],
                 "generic_only": [], "plan_diag": None}, **k)


def test_record_pass_needs_real_solver_evidence():
    ok = MV.part_record(_part(), summary=_summary())
    assert ok["status"] == "PASS" and ok["real_solver"] and ok["solvers"] == ["code_aster"]
    generic = MV.part_record(_part(), summary=_summary(real_solvers=[], generic_only=["static_stress"], required_tests_status={"static_stress": {"status": "GENERIC"}}),
                             prep={"plan_note": "no default load case fits this geometry: x"})
    assert generic["status"] == "NOT_TESTED" and "not verified by the solver" in generic["reasons"][0] and "x" in generic["reasons"][0]


def test_record_gate_failure_stays_fail_even_without_solver():
    r = MV.part_record(_part(), summary=_summary(passed_gate=False, reasons=["Health score 34 below 75"], real_solvers=[]))
    assert r["status"] == "FAIL" and "Health score" in r["reasons"][0]


def test_record_required_test_problem_fails():
    r = MV.part_record(_part(), summary=_summary(required_problems={"buckling": {"status": "NOT_PLANNED"}}))
    assert r["status"] == "FAIL" and any("buckling" in x for x in r["reasons"])


def test_record_skip_error_noscript_and_purchased():
    assert MV.part_record(_part(), prep={"skip": "material 'ABS' is not in the strength database"})["status"] == "NOT_TESTED"
    assert MV.part_record(_part(), error="boom")["status"] == "ERROR"
    assert MV.part_record(_part(script=None))["status"] == "NOT_TESTED"
    b = MV.part_record(_part(**{"class": "purchased", "force_n": 50, "datasheet_rating": {"max_force_n": 30}}))
    assert b["status"] == "FAIL" and "exceeds the rated" in b["reasons"][0]
    assert MV.part_record(_part(**{"class": "purchased"}))["status"] == "NOT_TESTABLE"


def test_record_housed_component_misfit_fails():
    r = MV.part_record(_part(), summary=_summary(), fit={"ok": False, "reason": "battery does not fit"})
    assert r["status"] == "FAIL" and "battery" in r["reasons"][-1]


def test_summarize_result_flattens_solver_tests():
    res = {"refinement": {"passed_quality_gate": True, "final_reasons": []}, "analytical_fea": {"safety_factor": 9.0, "method": "test_plan_code_aster", "stress": {"von_mises_mpa": 12}},
           "required_tests_status": {"static_stress": {"status": "PASS"}},
           "test_plan_results": {"results": [{"test_id": "t1", "type": "static_stress", "status": "PASS", "solver": "code_aster", "material": "pla_plastic",
                                              "metrics": {"safety_factor": 2.5, "von_mises_mpa": 20.0, "max_deflection_mm": 0.4}, "criteria": [{"name": "safety_factor", "pass": True}]},
                                             {"test_id": "t2", "type": "static_stress", "status": "FAIL", "solver": "code_aster", "metrics": {"safety_factor": 0.5},
                                              "criteria": [{"name": "safety_factor", "required": ">= 1", "actual": 0.5, "pass": False}]}]},
           "test_plan_diag": {"source": "uploaded test plan file", "error": "x", "noise": 1}}
    s = MV.summarize_result({}, res)
    assert s["real_solvers"] == ["code_aster"] and s["min_safety_factor"] == 0.5
    assert s["tests"][0]["safety_factor"] == 2.5 and s["tests"][0]["deflection_mm"] == 0.4
    assert "safety_factor 0.5" in s["tests"][1]["criteria_failed"][0]
    assert s["plan_diag"] == {"source": "uploaded test plan file", "error": "x"}


def test_summarize_result_generic_only_has_no_solver_evidence():
    res = {"refinement": {"passed_quality_gate": True}, "analytical_fea": {"safety_factor": 4.0, "method": "multi_section_v8"},
           "required_tests_status": {"static_stress": {"status": "GENERIC"}}}
    s = MV.summarize_result({}, res)
    assert s["real_solvers"] == [] and s["generic_only"] == ["static_stress"]


# ------------------------------------------------------------------------------------------------ roll-up
def _rec(status, **k):
    return dict({"part_id": status, "part_name": status.title(), "class": "designed", "status": status, "reasons": [status.lower() + " because"], "required_defaulted": False,
                 "deferred_open": [], "real_solver": status in ("PASS", "FAIL")}, **k)


def test_rollup_verdicts():
    assert MV.rollup([_rec("PASS"), _rec("PASS", part_name="b")])["verdict"] == "PASS"
    assert MV.rollup([_rec("PASS"), _rec("NOT_TESTED")])["verdict"] == "INCOMPLETE"
    assert MV.rollup([_rec("PASS"), _rec("NOT_TESTED"), _rec("FAIL")])["verdict"] == "FAIL"
    assert MV.rollup([_rec("ERROR")])["verdict"] == "FAIL"
    assert MV.rollup([_rec("PASS", deferred_open=["fatigue"])])["verdict"] == "INCOMPLETE"
    assert MV.rollup([_rec("PASS", deferred_open=["fatigue"])], {"deferred": "ignore"})["verdict"] == "PASS"
    pur = _rec("NOT_TESTABLE", **{"class": "purchased"})
    assert MV.rollup([_rec("PASS"), pur])["verdict"] == "PASS" and MV.rollup([_rec("PASS"), pur], {"purchased": "strict"})["verdict"] == "INCOMPLETE"


def test_rollup_coverage_counts_every_part():
    recs = [_rec("PASS", plan_source="default-assumed"), _rec("FAIL", part_name="f", min_safety_factor=0.4), _rec("ERROR", part_name="e"), _rec("NOT_TESTED", part_name="n"),
            _rec("NOT_TESTABLE", part_name="b", **{"class": "purchased"})]
    r = MV.rollup(recs)
    c = r["coverage"]
    assert c["parts"] == 5 and c["designed"] == 4 and c["tested"] == 2 and c["passed"] == 1 and c["failed"] == 1 and c["errors"] == 1 and c["not_tested"] == 1 and c["not_testable"] == 1
    assert c["solver_verified"] == 2 and c["assumed_load_case"] == 1
    assert r["weakest_part"] == {"part": "f", "min_safety_factor": 0.4}


# ------------------------------------------------------------------------------------------------ preparation with a fake CAD kernel
class _V:
    def __init__(self, x, y, z):
        self.X, self.Y, self.Z = x, y, z


class _Solid:
    def __init__(self, dx, dy, dz):
        self._bb = type("BB", (), {"min": _V(0, 0, 0), "max": _V(dx, dy, dz)})()

    def bounding_box(self):
        return self._bb


def _env(solid=None, err=None, resolves=("min_x",), seen=None):
    async def rpt(obj, plan, dry_run=False):
        assert dry_run
        at = plan["tests"][0]["constraints"][0]["faces"]["at"]
        if seen is not None:
            seen.append(at)
        return {"overall": "RESOLVED"} if at in resolves else {"overall": "PLAN_ERROR", "results": [{"error": f"no plane at {at}"}]}
    return {"materials": {k: {} for k in KEYS}, "execute": lambda script: (solid, err), "run_plan_tests": rpt}


def _prep(part, env, policy=POLICY):
    return asyncio.run(MV.prepare_part(part, TH, policy, env))


def test_prepare_builds_default_plan_and_resolves_material():
    p = _part(material="PLA", force_n=150, force_dir="-z")
    r = _prep(p, _env(_Solid(30, 20, 3)))
    assert r["material_used"] == "pla_plastic" and r["plan_source"] == "default-assumed" and r["skip"] is None
    plan = json.loads(r["plan_json"])
    assert plan["tests"][0]["loads"][0]["force_n"] == 150 and "ASSUMED" in r["assumption"]


def test_prepare_falls_back_to_the_next_axis_and_reports_when_nothing_fits():
    seen = []
    r = _prep(_part(material="aluminum_6061"), _env(_Solid(80, 20, 3), resolves=("min_y",), seen=seen))
    assert seen == ["min_x", "min_y"] and r["plan_source"] == "default-assumed" and json.loads(r["plan_json"])["tests"][0]["constraints"][0]["faces"]["at"] == "min_y"
    r = _prep(_part(material="aluminum_6061"), _env(_Solid(80, 20, 3), resolves=()))
    assert r["plan_json"] is None and r["plan_source"] == "none" and "no default load case fits" in r["plan_note"] and "no plane at min_x" in r["plan_note"]


def test_prepare_keeps_supplied_and_embedded_plans_untouched():
    env = _env(_Solid(1, 1, 1))
    assert _prep(_part(material="pla", test_plan={"tests": [{"id": "a"}]}), env)["plan_source"] == "supplied"
    assert json.loads(_prep(_part(material="pla", test_plan={"tests": [{"id": "a"}]}), env)["plan_json"]) == {"tests": [{"id": "a"}]}
    assert _prep(_part(material="pla", test_plan='{"tests":[]}'), env)["plan_source"] == "supplied"
    r = _prep(_part(material="pla", script="TEST_PLAN = {}\nresult = 1"), env)
    assert r["plan_source"] == "embedded in script" and r["plan_json"] is None


def test_prepare_unknown_material_is_skipped_not_aluminum():
    r = _prep(_part(material="ABS"), _env(_Solid(1, 1, 1)))
    assert r["skip"] and "ABS" in r["skip"] and r["material_used"] is None
    r = _prep(_part(material="ABS"), _env(_Solid(1, 1, 1)), dict(POLICY, unknown_material="auto"))
    assert r["skip"] is None and r["material_used"] == "auto" and "guessed" in r["material_warning"]


def test_prepare_generic_material_is_reported():
    r = _prep(_part(material="aluminum"), _env(_Solid(10, 10, 10)))
    assert r["material_used"] == "aluminum_6061" and "generic" in r["material_warning"]


def test_prepare_require_plan_policy_and_script_errors():
    r = _prep(_part(material="pla"), _env(_Solid(1, 1, 1)), dict(POLICY, default_plan="require_plan"))
    assert r["skip"] and "no test plan" in r["skip"]
    r = _prep(_part(material="pla"), _env(None, err="Script syntax error"))
    assert r["plan_json"] is None and "Script syntax error" in r["plan_note"] and r["skip"] is None     # the pipeline reports the real error


def test_prepare_without_kernel_env_runs_without_a_plan():
    r = _prep(_part(material="pla"), {"materials": {k: {} for k in KEYS}})
    assert r["plan_json"] is None and r["plan_source"] == "none"


# ------------------------------------------------------------------------------------------------ orchestration
def _spec(*parts):
    return MV.normalize_spec({"macro_name": "m", "parts": list(parts)}, PARSE)


def test_every_micro_part_gets_a_record_and_errors_are_isolated():
    spec = _spec({"part_id": "a", "part_name": "A", "script": "x", "material": "pla"}, {"part_id": "b", "part_name": "B", "script": "x", "material": "ABS"},
                 {"part_id": "c", "part_name": "C", "script": "x", "material": "pla"}, {"part_id": "d", "part_name": "D", "manufacturing_method": "3D printed"},
                 {"part_id": "e", "part_name": "E", "manufacturing_method": "purchased"})
    calls = []

    async def run_part(p, th, required, prep):
        calls.append(p["part_id"])
        if p["part_id"] == "c":
            raise RuntimeError("kernel crashed")
        return {"refinement": {"passed_quality_gate": True}, "analytical_fea": {"safety_factor": 5.0, "method": "test_plan_code_aster"},
                "required_tests_status": {"static_stress": {"status": "PASS"}},
                "test_plan_results": {"results": [{"test_id": "t", "type": "static_stress", "status": "PASS", "solver": "code_aster", "metrics": {"safety_factor": 5.0}}]}}

    async def prepare(p, th, policy):
        return await MV.prepare_part(p, th, policy, _env(_Solid(30, 20, 3)))

    rep = asyncio.run(MV.verify_macro(spec, run_part, prepare=prepare))
    st = {r["part_id"]: r["status"] for r in rep["parts"]}
    assert st == {"a": "PASS", "b": "NOT_TESTED", "c": "ERROR", "d": "NOT_TESTED", "e": "NOT_TESTABLE"}
    assert calls == ["a", "c"]                                    # the unknown-material part never reached the pipeline
    assert "kernel crashed" in next(r for r in rep["parts"] if r["part_id"] == "c")["reasons"][0]
    assert rep["verdict"] == "FAIL" and rep["coverage"]["parts"] == 5
    assert any("ABS" in a for a in rep["next_actions"]) or any("generate the design" in a for a in rep["next_actions"])


def test_selftest_spec_is_well_formed():
    n = MV.normalize_spec(MV.selftest_spec(), PARSE)
    assert [p["class"] for p in n["parts"]] == ["designed", "designed", "purchased", "designed"]
    assert n["parts"][3]["script"] is None


# ------------------------------------------------------------------------------------------------ end to end (needs a running stack)
BACKEND = os.environ.get("LUMEXA_BACKEND_URL", "").rstrip("/")
needs_stack = pytest.mark.skipif(not BACKEND, reason="set LUMEXA_BACKEND_URL to a running backend with the Code_Aster solver service behind it")


def _get(path, timeout=600):
    return json.load(urllib.request.urlopen(BACKEND + path, timeout=timeout))


def _post_job(spec, timeout=900):
    req = urllib.request.Request(BACKEND + "/verify-macro-async", data=json.dumps(spec).encode(), headers={"content-type": "application/json"})
    jid = json.load(urllib.request.urlopen(req, timeout=60))["job_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = _get(f"/job/{jid}", 60)
        if j.get("status") != "running":
            return j
        time.sleep(2)
    raise AssertionError("verification job did not finish")


@needs_stack
def test_e2e_selftest_known_verdicts_with_the_real_solver():
    r = _get("/verify-macro-selftest")
    assert r["ok"], r
    assert r["statuses"] == {"block": "PASS", "tab": "FAIL", "bearing": "FAIL", "bracket": "NOT_TESTED"}
    assert r["solvers"] == {"block": ["code_aster"], "tab": ["code_aster"]}
    assert r["tab_material"] == "pla_plastic"
    assert 0.25 < r["tab_safety_factor"] < 0.45                 # hand calculation: sigma = 6 F L / (b h^2) = 150 MPa against a 50 MPa yield -> 0.33
    assert r["block_safety_factor"] > 5


@needs_stack
def test_e2e_material_changes_the_verdict():
    """Same geometry, same load: only the material differs - proves the part's own material reaches the solver (it used to fall back to aluminium)."""
    sp = MV.selftest_spec()
    tab = next(p for p in sp["parts"] if p["part_id"] == "tab")
    out = {}
    for mat in ("PLA", "aluminum_6061"):
        j = _post_job({"macro_name": mat, "thresholds": {"min_safety_factor": 1.5}, "parts": [dict(tab, material=mat)]})
        assert j.get("ok") and j.get("parts"), j                  # GET /job/{id} returns the finished result itself
        rec = j["parts"][0]
        assert rec["real_solver"] and rec["solvers"] == ["code_aster"]
        out[mat] = rec
    assert out["PLA"]["status"] == "FAIL" and out["aluminum_6061"]["status"] == "PASS"
    assert out["aluminum_6061"]["min_safety_factor"] > 4 * out["PLA"]["min_safety_factor"]
