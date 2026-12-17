"""Tests for the organic geometry engine (loge) against known answers. Run: python -m pytest tests/test_loge.py
(or python tests/test_loge.py). Tests that need the geometry stack (manifold3d, scikit-image, trimesh) or the web stack skip when it is missing."""
import asyncio
import copy
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loge import frame as FR  # noqa: E402
from loge import growth as G  # noqa: E402
from loge import skeleton as S  # noqa: E402

MAT = {"aluminum_6061": {"density": 2.70, "youngs_modulus_gpa": 68.9, "yield_strength_mpa": 276, "poissons_ratio": 0.33}}
STEEL_LIKE = {"E_mpa": 68900.0, "nu": 0.33, "yield_mpa": 276.0, "density_g_cm3": 2.7}
NOP = lambda **k: None  # noqa: E731


def _api():
    pytest.importorskip("fastapi")
    from loge import api
    return api


def _engine():
    pytest.importorskip("manifold3d")
    pytest.importorskip("skimage")
    pytest.importorskip("trimesh")
    from loge import engine
    return engine


def _y_bracket():
    return json.loads(asyncio.run(_api().fake_architect("", [])))


# ------------------------------------------------------------------------------------------------ skeleton
def test_skeleton_validation_catches_bad_input():
    ok = {"a": {"pos": [0, 0, 0], "r": 3}, "b": {"pos": [0, 0, 20], "r": 3}}
    assert S.Skeleton(ok, {"b1": {"a": "a", "b": "b"}}).ok()
    assert not S.Skeleton(ok, {"b1": {"a": "a", "b": "nope"}}).ok()                       # unknown node
    assert not S.Skeleton(ok, {"b1": {"a": "a", "b": "b", "wall": 3}}).ok()                # wall must be smaller than the radius
    assert not S.Skeleton({"a": {"pos": [0, 0], "r": 3}, "b": ok["b"]}, {"b1": {"a": "a", "b": "b"}}).ok()   # pos needs 3 numbers
    steep = S.Skeleton({"a": {"pos": [0, 0, 0], "r": 9}, "b": {"pos": [0, 0, 5], "r": 1}}, {"b1": {"a": "a", "b": "b"}})
    assert steep.ok() and any("sphere" in w for w in steep.warnings)


def test_parse_command_handles_the_common_edits():
    sk = S.Skeleton(
        {"n0": {"pos": [0, 0, 0], "r": 7}, "n1": {"pos": [0, 0, 45], "r": 5}, "n2": {"pos": [30, 0, 80], "r": 3}},
        {"b1": {"a": "n0", "b": "n1", "role": "main"}, "b2": {"a": "n1", "b": "n2", "role": "arm"}})
    assert S.parse_command("increase the b2 radius by 15%", sk) == [{"op": "scale_radius", "branch": "b2", "factor": pytest.approx(1.15)}]
    assert S.parse_command("reduce b1 radius by 10 %", sk) == [{"op": "scale_radius", "branch": "b1", "factor": pytest.approx(0.9)}]
    assert S.parse_command("increase the radius of all branches by 20%", sk) == [{"op": "scale_all", "factor": pytest.approx(1.2)}]
    assert S.parse_command("remove the branch b2", sk) == [{"op": "remove_branch", "branch": "b2"}]
    assert S.parse_command("move node n2 by 0 0 10", sk) == [{"op": "move_node", "id": "n2", "delta": [0.0, 0.0, 10.0]}]
    assert S.parse_command("add a rib between n0 and n2", sk) == [{"op": "add_branch", "from": "n0", "to": "n2"}]
    assert S.parse_command("make it prettier", sk) is None                                 # needs the language model
    assert S.parse_command("thicken everything by 20%", sk) is None                         # no quantity noun (radius / size ...): left to the model


def test_apply_ops_is_atomic_and_reports_changes():
    sk = S.Skeleton({"a": {"pos": [0, 0, 0], "r": 4}, "b": {"pos": [0, 0, 30], "r": 3}, "c": {"pos": [20, 0, 40], "r": 2}},
                    {"b1": {"a": "a", "b": "b"}, "b2": {"a": "b", "b": "c"}})
    new, changed, removed, _ = S.apply_ops(sk, [{"op": "scale_radius", "branch": "b2", "factor": 1.5}])
    assert changed == ["b2"] and removed == [] and sk.radii("b2") == (3.0, 2.0)            # the original is untouched
    assert new.radii("b2") == pytest.approx((4.5, 3.0))
    with pytest.raises(S.SkeletonError):
        S.apply_ops(sk, [{"op": "scale_radius", "branch": "zz", "factor": 2}])
    with pytest.raises(S.SkeletonError):
        S.apply_ops(sk, [{"op": "set_wall", "branch": "b1", "wall": 99}])                  # would make the skeleton invalid
    assert sk.hash() == S.Skeleton(sk.nodes, sk.branches).hash()


# ------------------------------------------------------------------------------------------------ frame solver
@pytest.mark.parametrize("direction", [[1, 0, 0], [0, 0, 1], [1, 1, 1]])
def test_frame_cantilever_matches_beam_theory(direction):
    d = np.array(direction, float) / np.linalg.norm(direction)
    L, r, P = 100.0, 5.0, 100.0
    sk = S.Skeleton({"a": {"pos": [0, 0, 0], "r": r}, "b": {"pos": (d * L).tolist(), "r": r}}, {"b1": {"a": "a", "b": "b"}})
    perp = np.cross(d, [0.3, 0.5, 0.8])
    perp /= np.linalg.norm(perp)
    res = FR.analyse(sk, STEEL_LIKE, [{"node": "b", "force": (perp * P).tolist()}], ["a"], subdiv=8)
    I = np.pi * r ** 4 / 4
    assert res["max_displacement_mm"] == pytest.approx(P * L ** 3 / (3 * 68900 * I), rel=1e-3)      # P L^3 / 3EI
    assert res["max_von_mises_mpa"] == pytest.approx(P * L * r / I, rel=0.02)                      # M r / I (+ a little shear)


def test_frame_stress_on_a_tapered_beam_matches_closed_form_and_does_not_depend_on_the_mesh():
    L, P, ra, rb = 100.0, 40.0, 6.0, 3.0
    sk = S.Skeleton({"a": {"pos": [0, 0, 0], "r": ra}, "b": {"pos": [L, 0, 0], "r": rb}}, {"b1": {"a": "a", "b": "b"}})
    x = np.linspace(0, L, 100001)
    r = ra + (rb - ra) * x / L
    exact = float((P * (L - x) * r / (np.pi * r ** 4 / 4)).max())                                   # peak bending stress along the taper
    got = [FR.analyse(sk, STEEL_LIKE, [{"node": "b", "force": [0, 0, -P]}], ["a"], subdiv=n)["max_von_mises_mpa"] for n in (2, 4, 16)]
    assert max(got) - min(got) < 0.02 * exact                                                       # was +-15 % when stress used the element's mean radius
    assert got[1] == pytest.approx(exact, rel=0.01)


def test_sizing_reaches_the_target_and_agrees_with_verification():
    spec = _y_bracket()
    sk = S.Skeleton.from_dict(spec)
    mat = {"E_mpa": 68900.0, "nu": 0.33, "yield_mpa": 276.0, "density_g_cm3": 2.7}
    sized, hist, final = FR.auto_size(sk, mat, spec["loads"], spec["supports"], target_sf=2.5)
    assert final["safety_factor"] == pytest.approx(2.5, abs=0.15)
    again = FR.analyse(sized, mat, spec["loads"], spec["supports"])                                 # the verdict the pipeline computes afterwards
    assert again["safety_factor"] == pytest.approx(final["safety_factor"], rel=1e-6)


# ------------------------------------------------------------------------------------------------ growth
def _path_points(sp):
    return np.array([n["pos"] for n in sp["nodes"].values()] + [v for b in sp["branches"].values() for v in b.get("via", [])])


def _min_gap(pts):
    from scipy.spatial import cKDTree
    return float(cKDTree(pts).query(pts, k=2)[0][:, 1].min())


def test_grow_does_not_oscillate_between_opposite_attractors():
    att = [[30, 0, 60], [-30, 0, 60], [0, 30, 80], [0, -30, 80]]                                    # the last two pull the tip in opposite directions
    sp, info = G.grow([0, 0, 0], att, step=6.0, tip_radius=1.5, trunk=12)
    assert info["unreached_attractors"] == 0
    assert len(_path_points(sp)) < 60                                                               # it used to loop to max_iter: 503 points
    assert _min_gap(_path_points(sp)) > 0.4 * 6.0                                                   # no revisited / duplicate nodes
    assert S.Skeleton.from_dict(sp).ok()


def test_grow_random_layouts_reach_everything_without_duplicates():
    rng = np.random.default_rng(7)
    for i in range(25):
        n = int(rng.integers(2, 12))
        att = np.c_[rng.uniform(-50, 50, n), rng.uniform(-50, 50, n), rng.uniform(40, 120, n)]
        sp, info = G.grow([0, 0, 0], att.tolist(), step=6.0, tip_radius=1.5, trunk=float(rng.choice([0, 12])), seed=i)
        assert info["unreached_attractors"] == 0, (i, info)
        assert _min_gap(_path_points(sp)) > 0.4 * 6.0, i
        assert S.Skeleton.from_dict(sp).ok(), i


def test_grow_pipe_model_thickens_toward_the_root():
    sp, _ = G.grow([0, 0, 0], [[20, 0, 40], [-20, 0, 40], [0, 20, 50]], step=5.0, tip_radius=1.0, trunk=10)
    radii = {k: v["r"] for k, v in sp["nodes"].items()}
    assert radii["n0"] == max(radii.values()) and radii["n0"] > 1.0


def test_morph_interpolates_and_checks_topology():
    a = {"nodes": {"a": {"pos": [0, 0, 0], "r": 2}, "b": {"pos": [0, 0, 10], "r": 2}}, "branches": {"b1": {"a": "a", "b": "b", "r_a": 2, "r_b": 2}}}
    b = copy.deepcopy(a)
    b["nodes"]["b"]["pos"] = [0, 0, 20]
    b["branches"]["b1"]["r_a"] = 4
    mid = G.morph(a, b, 0.5)
    assert mid["nodes"]["b"]["pos"] == [0.0, 0.0, 15.0] and mid["branches"]["b1"]["r_a"] == 3.0
    b["nodes"]["c"] = {"pos": [1, 1, 1], "r": 1}
    with pytest.raises(ValueError):
        G.morph(a, b, 0.5)


# ------------------------------------------------------------------------------------------------ engine
def test_parse_ops_accepts_only_a_list_of_operations():
    api = _api()
    assert api.parse_ops('Sure: [{"op": "scale_radius", "branch": "b1", "factor": 1.2}]') == [{"op": "scale_radius", "branch": "b1", "factor": 1.2}]
    assert api.parse_ops("```json\n[{\"op\": \"remove_branch\", \"branch\": \"b1\"}]\n```")
    for bad in ("no json here", "[1, 2, 3]", "[]", '[{"branch": "b1"}]', json.dumps(_y_bracket())):
        assert api.parse_ops(bad) is None, bad


def test_engine_builds_a_watertight_solid_with_an_exact_bore():
    api = _api()
    ctx = dict(MATERIALS=MAT, llm_text=api.fake_architect)
    r = api.run_pipeline(ctx, _y_bracket(), {"size": True}, NOP, OrderedDict())
    assert r["passed"], r["checks"]
    assert r["report"]["watertight"] and r["report"]["components"] == 1
    seat = r["report"]["interfaces"][0]
    assert seat["ok"] and seat["measured_diameter_mm"] == pytest.approx(16.0, abs=0.02)
    assert r["interfaces_step_base64"] and r["mesh"]["stl_base64"]


def test_full_rebuild_after_an_edit_uses_the_new_skeleton():
    """Regression: regenerate() took the full-rebuild path (extent / blend changed) but re-meshed the OLD skeleton."""
    E = _engine()
    spec = _y_bracket()
    for ops in ([{"op": "move_node", "id": "n2", "delta": [-120, 0, 60]}], [{"op": "set_blend", "blend_mm": 5.0}]):
        eng = E.OrganicEngine(copy.deepcopy(spec), 2.7)
        eng.build()
        new, *_ = S.apply_ops(eng.sk, ops)
        spec2 = dict(spec, skeleton=new.to_dict())
        rep = eng.regenerate(spec2)
        fresh = E.OrganicEngine(spec2, 2.7)
        ref = fresh.build()
        assert rep["regeneration"]["mode"] == "full"
        assert rep["volume_mm3"] == pytest.approx(ref["volume_mm3"], rel=1e-9) and rep["bbox_mm"] == ref["bbox_mm"]


def test_local_regeneration_matches_a_from_scratch_field():
    E = _engine()
    spec = _y_bracket()
    for ops in ([{"op": "scale_radius", "branch": "b3", "factor": 1.2}], [{"op": "move_node", "id": "n3", "delta": [5, 0, -8]}],
                [{"op": "remove_branch", "branch": "b3"}]):
        eng = E.OrganicEngine(copy.deepcopy(spec), 2.7)
        eng.build()
        grid = eng.cache["grid"]
        new, *_ = S.apply_ops(eng.sk, ops)
        rep = eng.regenerate(dict(spec, skeleton=new.to_dict()))
        assert rep["regeneration"]["mode"] == "local"
        acc_o, acc_i = eng._accumulate(new, grid, np.zeros(3, int), tuple(grid["dims"]))
        ref = eng._assemble(acc_o, acc_i, grid, new)
        band = np.abs(ref) < 6.0                                                                   # only the surface matters, far-field values saturate
        assert np.abs(eng.last["field"] - ref)[band].max() < 0.1
        assert int(((eng.last["field"] < 0) != (ref < 0)).sum()) <= 5


def test_changed_reinforcement_forces_a_full_rebuild():
    E = _engine()
    spec = _y_bracket()
    eng = E.OrganicEngine(copy.deepcopy(spec), 2.7)
    eng.build()
    spec2 = dict(spec, reinforce=[{"node": "n1", "radius": 9}])
    rep = eng.regenerate(spec2)
    ref = E.OrganicEngine(spec2, 2.7).build()
    assert rep["regeneration"]["mode"] == "full" and rep["volume_mm3"] == pytest.approx(ref["volume_mm3"], rel=1e-9)


def test_hollow_channel_lattice_and_every_interface_type_build():
    api = _api()
    E = _engine()
    ctx = dict(MATERIALS=MAT, llm_text=api.fake_architect)
    lat = _y_bracket()
    lat["lattice"] = {"type": "gyroid", "cell_mm": 6, "thickness_mm": 0.8, "skin_mm": 1.5}
    r = api.run_pipeline(ctx, lat, {"size": False}, NOP, OrderedDict())
    assert r["report"]["watertight"] and r["report"]["components"] == 1 and r["report"]["genus"] > 10   # a real lattice has many loops
    spec = {"name": "manifold", "material": "aluminum_6061",
            "skeleton": {"nodes": {"a": {"pos": [0, 0, 0], "r": 8}, "b": {"pos": [0, 0, 50], "r": 8}, "c": {"pos": [40, 0, 70], "r": 6}},
                         "branches": {"ch": {"a": "a", "b": "b", "role": "channel", "wall": 2.0, "open_ends": ["a"]}, "arm": {"a": "b", "b": "c", "role": "arm"}}, "blend_mm": 3.0},
            "interfaces": [{"id": "pad", "type": "flat_pad", "center": [0, 0, -8], "axis": [0, 0, -1], "size": [24, 24], "thickness": 3},
                           {"id": "h1", "type": "hole", "center": [40, 0, 76], "axis": [0, 0, 1], "diameter": 5, "depth": 8, "trim": True},
                           {"id": "bs", "type": "boss", "center": [0, 0, 58], "axis": [0, 1, 0], "boss_diameter": 10, "depth": 6}],
            "resolution": {"voxel_mm": 0.8}}
    eng = E.OrganicEngine(spec, 2.7)
    rep = eng.build(1.0)
    assert rep["watertight"] and rep["components"] == 1
    assert all(c["ok"] for c in rep["interfaces"]), rep["interfaces"]
    assert eng.interfaces_step_bytes()[:13] == b"ISO-10303-21;"


def test_a_failing_interface_gets_one_actionable_hint():
    api = _api()
    ctx = dict(MATERIALS=MAT, llm_text=api.fake_architect)
    spec = _y_bracket()
    spec["loads"], spec["supports"] = [], []
    spec["interfaces"] = [{"id": "h1", "type": "hole", "center": [32, 0, 80], "axis": [0, 0, 1], "diameter": 5, "depth": 8}]      # at the node centre, no trim: body stands proud
    r = api.run_pipeline(ctx, spec, {"size": False}, NOP, OrderedDict())
    mine = [h for h in r["hints"] if "h1" in h]
    assert not r["passed"] and len(mine) == 1 and "trim" in mine[0]
    spec["interfaces"][0]["trim"] = True
    assert api.run_pipeline(ctx, spec, {"size": False}, NOP, OrderedDict())["passed"]


# ------------------------------------------------------------------------------------------------ the whole app
@pytest.fixture(scope="module")
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("build123d")
    pytest.importorskip("httpx")
    _engine()
    os.environ.update(AI_PROVIDER="nvidia", NVIDIA_API_KEY="test", KB_ENABLED="0", LOGE_FAKE_LLM="1")
    import warnings
    warnings.filterwarnings("ignore")
    import main                                                                                     # noqa: E402 (needs the env above)
    from fastapi.testclient import TestClient
    return TestClient(main.app)


def _job(c, resp):
    assert resp.status_code == 200, resp.text[:300]
    jid = resp.json()["job_id"]
    for _ in range(300):
        r = c.get(f"/job/{jid}")
        if r.status_code == 500:
            return {"error": r.json().get("detail")}
        if r.json().get("status") != "running":
            return r.json()
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_app_registers_the_organic_endpoints_and_the_selftest_passes(client):
    paths = {r.path for r in client.app.routes if hasattr(r, "path")}
    assert {"/organic-generate-async", "/organic-build-async", "/organic-edit-async", "/organic-grow", "/organic-selftest"} <= paths
    body = client.get("/organic-selftest").json()
    assert body["ok"], body["checks"]
    assert body["regeneration"]["mode"] == "local" and body["regeneration"]["changed_branches"] == ["b2"]


def test_generate_build_and_edit_flow_through_the_job_queue(client):
    gen = _job(client, client.post("/organic-generate-async", data={"prompt": "a Y bracket", "options": "{}"}))
    assert gen["ok"] and gen["passed"]
    spec = gen["spec"]
    opts = json.dumps({"size": False})
    built = _job(client, client.post("/organic-build-async", data={"spec": json.dumps(spec), "options": opts}))
    assert built["ok"] and built["passed"], built["checks"]                                          # a sized design must pass its own re-check
    edit = _job(client, client.post("/organic-edit-async", data={"spec": json.dumps(spec), "message": "increase the b2 radius by 15%", "options": opts}))
    assert edit["edit"]["how"] == "rule" and edit["edit"]["changed_branches"] == ["b2"] and edit["report"]["regeneration"]["mode"] == "local"
    assert edit["report"]["volume_mm3"] > built["report"]["volume_mm3"]
    ops = _job(client, client.post("/organic-edit-async", data={"spec": json.dumps(spec), "ops": json.dumps([{"op": "move_node", "id": "n3", "delta": [0, 0, 10]}]), "options": opts}))
    assert ops["edit"]["how"] == "ops" and ops["ok"]


def test_edit_endpoint_reports_bad_input_cleanly(client):
    spec = json.dumps(_y_bracket())
    assert client.post("/organic-edit-async", data={"spec": spec, "message": "  "}).status_code == 400
    assert client.post("/organic-edit-async", data={"spec": spec, "ops": '"oops"'}).status_code == 400
    assert client.post("/organic-build-async", data={"spec": "{oops"}).status_code == 400
    bad = _y_bracket()
    bad["skeleton"]["branches"]["b1"]["b"] = "nope"
    assert client.post("/organic-build-async", data={"spec": json.dumps(bad)}).status_code == 422
    missing = _job(client, client.post("/organic-edit-async", data={"spec": spec, "ops": json.dumps([{"op": "scale_radius", "branch": "b1"}])}))
    assert missing["ok"] is False and missing["stage"] == "edit" and "factor" in missing["reason"]
    unknown = _job(client, client.post("/organic-edit-async", data={"spec": spec, "ops": json.dumps([{"op": "scale_radius", "branch": "b9", "factor": 2}])}))
    assert unknown["ok"] is False and "b9" in unknown["reason"]
    assert client.get("/job/does-not-exist").status_code == 404


def test_grow_endpoint(client):
    r = client.post("/organic-grow", data={"root": "[0,0,0]", "attractors": json.dumps([[30, 0, 60], [-30, 0, 60], [0, 30, 80], [0, -30, 80]]),
                                           "params": json.dumps({"step": 6, "tip_radius": 1.5, "trunk": 12})})
    assert r.status_code == 200 and r.json()["info"]["unreached_attractors"] == 0
    assert client.post("/organic-grow", data={"root": "[0,0,0]", "attractors": "[]"}).status_code == 422


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn) and not hasattr(fn, "pytestmark"):
            try:
                fn() if "client" not in fn.__code__.co_varnames[:fn.__code__.co_argcount] else None
                print("PASS", name)
            except pytest.skip.Exception as exc:
                print("SKIP", name, "-", exc)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print("FAIL", name, "-", repr(exc)[:200])
    print("(parametrized and app-level tests: run with python -m pytest tests/test_loge.py)")
    sys.exit(1 if failed else 0)
