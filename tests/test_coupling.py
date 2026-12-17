"""coupling: mapping, acceleration, schemes, remote workers, preCICE config.  Pure numpy/scipy tests always run;
tests that need preCICE (PRECICE_PYTHON), PyChrono or the Code_Aster service skip themselves when those are absent."""
import json
import os
import sys
import urllib.request

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from coupling import Coupling, Link, Mapping, RemoteParticipant, CallableParticipant, make_acceleration   # noqa: E402
from coupling import benchmarks as B                                                                       # noqa: E402
from coupling.accel import IQNILS, Aitken, Constant                                                        # noqa: E402
from coupling.precice_engine import build_config                                                           # noqa: E402

PRECICE_PY = os.environ.get("PRECICE_PYTHON")
CCX_URL = os.environ.get("CCX_SERVICE_URL", "http://127.0.0.1:8000")


def _have(url):
    try:
        urllib.request.urlopen(url.rstrip("/") + "/health", timeout=2)
        return True
    except Exception:
        return False


def _py_has(mod):
    import subprocess
    return bool(PRECICE_PY) and subprocess.run([PRECICE_PY, "-c", f"import {mod}"], capture_output=True).returncode == 0


# ---------------------------------------------------------------------------------------------- mapping
@pytest.mark.parametrize("method", ["rbf", "idw", "nearest"])
def test_conservative_mapping_keeps_the_total_force(method):
    r = B.force_mapping(method=method)
    assert r["ok"], r
    assert r["force_sum_error_n"] < 1e-9


def test_rbf_conservative_mapping_keeps_the_moment_and_consistent_is_linear_exact():
    r = B.force_mapping(method="rbf")
    assert r["moment_error_nmm"] < 1e-6 and r["linear_field_error"] < 1e-6


def test_rbf_handles_flat_and_collinear_patches():
    rng = np.random.default_rng(0)
    flat = np.c_[rng.random((60, 2)) * 10, np.zeros(60)]                       # all in z = 0: the polynomial must drop the dead axis
    tgt = np.c_[rng.random((25, 2)) * 10, np.zeros(25)]
    f = lambda X: 2 + X[:, 0] - 3 * X[:, 1]
    assert np.abs(Mapping(flat, tgt, "consistent", "rbf").apply(f(flat)) - f(tgt)).max() < 1e-8
    line = np.c_[np.zeros(30), np.linspace(0, 1, 30), np.zeros(30)]
    assert np.abs(Mapping(line, line[::2] + [0, 0.001, 0], "consistent", "rbf").apply(np.linspace(0, 1, 30)) - (np.linspace(0, 1, 30)[::2] + 0.001)).max() < 1e-8


def test_idw_copies_coincident_points_and_rows_sum_to_one():
    P = np.random.default_rng(1).random((20, 3))
    m = Mapping(P, P[:5], "consistent", "idw")
    assert np.allclose(m.apply(np.arange(20.0)), np.arange(5.0))
    assert np.allclose(Mapping(P, np.random.default_rng(2).random((7, 3)), "consistent", "idw").apply(np.ones(20)), 1.0)


def test_rbf_falls_back_to_idw_for_big_meshes(monkeypatch):
    import coupling.mapping as M
    monkeypatch.setattr(M, "RBF_MAX_POINTS", 10)
    m = Mapping(np.random.rand(30, 3), np.random.rand(30, 3), "consistent", "rbf")
    assert m.method == "idw" and "fallback" in m.info


# ---------------------------------------------------------------------------------------------- acceleration
def _fixed_point(accel, a=3.0, n=6, iters=60):
    """x -> (1 - a x) / 1 elementwise with coupling between components: the added-mass-like map has |rho| = a > 1."""
    A = -a * np.eye(n) + 0.3 * np.eye(n, k=1)
    b = np.ones(n)
    x = np.zeros(n)
    for k in range(iters):
        xt = A @ x + b
        if np.linalg.norm(xt - x) < 1e-12:
            return x, k
        x = accel.step(x, xt)
    return x, iters


def test_plain_fixed_point_diverges_but_aitken_and_iqn_converge():
    xp, kp = _fixed_point(Constant(relaxation=1.0), iters=12)
    assert np.abs(xp).max() > 1e3
    exact = np.linalg.solve(np.eye(6) + 3.0 * np.eye(6) - 0.3 * np.eye(6, k=1), np.ones(6))
    for acc in (Aitken(relaxation=0.3), IQNILS(relaxation=0.1)):
        x, k = _fixed_point(acc)
        assert k < 60 and np.allclose(x, exact, atol=1e-9), (type(acc).__name__, k)


def test_make_acceleration_rejects_unknown_names():
    with pytest.raises(ValueError):
        make_acceleration({"type": "magic"})


# ---------------------------------------------------------------------------------------------- native engine
def test_heat_strips_non_matching_meshes_native():
    r = B.heat_strips()
    assert r["ok"] and r["converged"] and r["max_error_over_range"] < 1e-3


def test_heat_strips_plain_dn_iteration_diverges_by_construction():
    r = B.heat_strips(accel={"type": "constant", "relaxation": 1.0}, max_iterations=12)
    assert not r["converged"]


@pytest.mark.parametrize("pair", [(23, 23), (33, 65), (65, 33)])
def test_heat_strips_converge_for_other_mesh_ratios(pair):
    assert B.heat_strips(n_left=pair[0], n_right=pair[1])["ok"]


def test_added_mass_iqn_and_aitken_converge_plain_diverges():
    assert B.added_mass()["ok"]
    assert B.added_mass(accel={"type": "aitken", "relaxation": 0.3})["ok"]
    assert not B.added_mass(accel={"type": "constant", "relaxation": 1.0}, max_iterations=12)["converged"]


def test_serial_explicit_staggered_oscillator_with_a_python_mass():
    """pure python mass (symplectic Euler) + spring-damper, explicit serial coupling, against the closed form: first-order in dt."""
    class Mass(CallableParticipant):
        pass
    m, k, c, x0, dt, n = 1.0, 40.0, 0.8, 0.1, 5e-4, 4000

    def mass(dt_, inp, st):
        x, v = st
        v = v + dt_ * np.asarray(inp["Force"]).reshape(-1)[0] / m
        x = x + dt_ * v
        return {"Position": np.array([[x, 0, 0]]), "Velocity": np.array([[v, 0, 0]])}, (x, v)

    pts = {"Body": np.zeros((1, 3))}
    mass_p = CallableParticipant("Mass", pts, {"Force": "Body"}, {"Position": "Body", "Velocity": "Body"}, {"Force": 3, "Position": 3, "Velocity": 3}, mass, (x0, 0.0))
    cpl = Coupling({"Spring": B.SpringDamper(k, c), "Mass": mass_p}, [Link("Force", "Spring", "Mass", mapping="nearest"), Link("Position", "Mass", "Spring", mapping="nearest"),
                                                                       Link("Velocity", "Mass", "Spring", mapping="nearest")], scheme="serial-explicit", first="Spring", second="Mass")
    res = cpl.run(n, dt)
    x = res["outputs"]["Mass"]["Position"][0, 0]
    w0 = np.sqrt(k / m)
    z = c / (2 * np.sqrt(k * m))
    wd = w0 * np.sqrt(1 - z * z)
    t = n * dt
    exact = np.exp(-z * w0 * t) * (x0 * np.cos(wd * t) + z * w0 * x0 / wd * np.sin(wd * t))
    assert abs(x - exact) / x0 < 0.02


def test_implicit_run_restores_participant_state_between_iterations():
    calls = []

    def counter(dt_, inp, st):
        calls.append(st)
        return {"Out": np.full((1, 1), 0.5 * float(np.asarray(inp.get("In", [[0.0]])).reshape(-1)[0]) + 1.0)}, st + 1

    P = lambda name, r, w: CallableParticipant(name, {"M": np.zeros((1, 3))}, r, w, {"In": 1, "Out": 1}, counter, 0)
    a, b = P("A", {"In": "M"}, {"Out": "M"}), P("B", {"In": "M"}, {"Out": "M"})
    a.info()["read"], a.info()["write"]
    cpl = Coupling({"A": a, "B": b}, [Link("Out", "A", "B", dst_data="In", mapping="nearest"), Link("Out", "B", "A", dst_data="In", mapping="nearest")], first="A", second="B",
                   acceleration={"type": "aitken", "relaxation": 0.5}, convergence=[{"data": "Out", "rel": 1e-10}], max_iterations=60)
    res = cpl.run(1, 1.0)
    assert res["converged"]
    assert max(calls) == 0, "every iteration must start from the saved (restored) state, not from the previous iteration's"


def test_link_validation_names_the_problem():
    a = B.Rod("solid", 4)
    b = B.Rod("fluid", 4)
    with pytest.raises(ValueError, match="must write"):
        Coupling({"Fluid": b, "Solid": a}, [Link("Nope", "Fluid", "Solid")], first="Fluid", second="Solid")


def test_a_failing_participant_raises_a_named_coupling_error():
    class Boom(B.Rod):
        def advance(self, dt, inputs):
            raise RuntimeError("solver crashed")
    from coupling import CouplingError
    cpl = Coupling({"Fluid": B.Rod("fluid", 4), "Solid": Boom("solid", 4)}, [Link("Pressure", "Fluid", "Solid"), Link("Displacement", "Solid", "Fluid")], first="Fluid", second="Solid")
    with pytest.raises(CouplingError, match="Solid.*solver crashed"):
        cpl.run(1, 1.0)


# ---------------------------------------------------------------------------------------------- remote worker + preCICE config
def test_remote_participant_matches_in_process_participant():
    kw = {"side": "solid", "n": 5, "k": 2.0}
    local = B.Rod(**kw)
    remote = RemoteParticipant("Solid", "coupling.benchmarks:Rod", kw)
    try:
        p = np.linspace(0, 1, 5).reshape(-1, 1)
        assert np.allclose(remote.advance(1.0, {"Pressure": p})["Displacement"], local.advance(1.0, {"Pressure": p})["Displacement"])
        tok = remote.save_state()
        remote.restore_state(tok)
        assert remote.info()["meshes"]["I"].shape == (5, 3)
    finally:
        remote.finalize()


def test_remote_participant_reports_adapter_errors_without_dying():
    r = RemoteParticipant("Solid", "coupling.benchmarks:Rod", {"side": "solid", "n": 3})
    try:
        with pytest.raises(RuntimeError, match="Pressure"):
            r.advance(1.0, {})
        assert r.advance(1.0, {"Pressure": np.ones((3, 1))})["Displacement"].shape == (3, 1)     # still serving
    finally:
        r.finalize()


def test_adapter_spec_is_recorded_for_json_constructors_only():
    assert B.Rod("solid", 4).adapter_spec() == ("coupling.benchmarks:Rod", {"side": "solid", "n": 4, "k": 1.0, "a": 3.0, "p0": 1.0, "name": None})
    assert B.WinklerFluid(np.zeros((2, 3)), [1, 1], -0.01, 1.0).adapter_spec() is None            # numpy argument: not JSON


def test_precice_config_has_what_preCICE_needs():
    cpl = Coupling({"Left": B.HeatStrip("dirichlet", 5, 1, 1, 100, 0), "Right": B.HeatStrip("neumann", 7, 1, 3, 0, 0)},
                   [Link("Flux", "Left", "Right"), Link("Temperature", "Right", "Left")], first="Left", second="Right",
                   acceleration={"type": "iqn-ils", "relaxation": 0.3}, convergence=[{"data": "Temperature", "rel": 1e-6}], max_iterations=25)
    xml = build_config(cpl, 1, 1.0, "/tmp/x")
    import re
    import xml.etree.ElementTree as ET
    root = ET.fromstring(re.sub(r"<(/?)([A-Za-z0-9-]+):([A-Za-z0-9-]+)", r"<\1\2__\3", xml))          # preCICE's prefixed tags are not namespaces
    tags = {e.tag for e in root.iter()}
    assert "coupling-scheme__serial-implicit" in tags and "acceleration__IQN-ILS" in tags and "relative-convergence-measure" in tags
    assert {m.get("name") for m in root.iter("mesh")} == {"Left.I", "Right.I"}
    assert [r.get("from") for r in root.iter("receive-mesh")] == ["Right"]
    assert {(e.get("data"), e.get("from")) for e in root.iter("exchange")} == {("Flux", "Left"), ("Temperature", "Right")}


def test_precice_engine_refuses_what_it_cannot_express():
    from coupling import CouplingError
    cpl = Coupling({"Fluid": B.Rod("fluid", 4), "Solid": B.Rod("solid", 4)}, [Link("Pressure", "Fluid", "Solid", mapping="idw"), Link("Displacement", "Solid", "Fluid")], first="Fluid", second="Solid")
    with pytest.raises(CouplingError, match="idw"):
        build_config(cpl, 1, 1.0, "/tmp/x")


# ---------------------------------------------------------------------------------------------- need real tools: skipped when absent
@pytest.mark.skipif(not _py_has("precice"), reason="needs pyprecice (set PRECICE_PYTHON to the conda env's python)")
@pytest.mark.parametrize("fn", [B.heat_strips, B.added_mass])
def test_real_precice_agrees_with_the_native_engine(fn):
    n, p = fn(engine="native"), fn(engine="precice", python=PRECICE_PY)
    assert n["ok"] and p["ok"]
    key = "max_error_over_range" if "max_error_over_range" in n else "relative_error"
    assert abs(n[key] - p[key]) < 1e-3


@pytest.mark.skipif(not _py_has("pychrono"), reason="needs pychrono (conda env in PRECICE_PYTHON)")
def test_pychrono_mass_with_spring_damper_matches_closed_form():
    r = B.chrono_oscillator(python=PRECICE_PY)
    assert r["ok"], r


@pytest.mark.skipif(not _have(CCX_URL), reason="needs the Code_Aster analysis service (CCX_SERVICE_URL)")
def test_real_aster_in_the_coupler_matches_beam_on_foundation():
    r = B.aster_winkler(solver_url=CCX_URL)
    assert r["ok"], r
    assert not B.aster_winkler(solver_url=CCX_URL, accel={"type": "constant", "relaxation": 1.0}, max_iterations=5)["converged"]


# ------------------------------------------------------------------------------------------------ HTTP-facing status / self-test (coupling/api.py)
def test_status_reports_engines_adapters_and_never_claims_what_is_missing(monkeypatch):
    from coupling import api
    monkeypatch.delenv("CCX_SERVICE_URL", raising=False)
    monkeypatch.setenv("PRECICE_PYTHON", sys.executable)
    s = api.status()
    assert s["engines"]["native"]["available"] and "serial-implicit" in s["engines"]["native"]["schemes"]
    assert s["adapters"]["code_aster"]["available"] is False and "CCX_SERVICE_URL" in s["adapters"]["code_aster"]["error"]
    assert s["adapters"]["elmer"]["experimental"] is True
    assert s["mappings"] == ["nearest", "idw", "rbf"] and "iqn-ils" in s["accelerations"]


def test_quick_selftest_runs_the_native_benchmarks_and_lists_what_it_skipped():
    from coupling import api
    r = api.selftest(quick=True)
    assert r["ok"] and len(r["results"]) == 4 and all(x["ok"] for x in r["results"])
    assert r["skipped"] and "quick" in r["skipped"][0]["reason"]


def test_full_selftest_skips_missing_solvers_with_a_reason(monkeypatch):
    from coupling import api
    monkeypatch.delenv("CCX_SERVICE_URL", raising=False)
    monkeypatch.setenv("PRECICE_PYTHON", sys.executable)
    monkeypatch.setitem(api._PROBE, (sys.executable, "precice"), {"available": False, "python": sys.executable, "error": "no module named precice"})
    monkeypatch.setitem(api._PROBE, (sys.executable, "pychrono"), {"available": False, "python": sys.executable, "error": "no module named pychrono"})
    r = api.selftest(quick=False)
    names = {s["name"]: s["reason"] for s in r["skipped"]}
    assert "precice" in names["heat_strips precice"] and "pychrono" in names["chrono_oscillator"] and "CCX_SERVICE_URL" in names["aster_winkler"]
    assert r["ok"]                                         # skipped is not failed, but it is never counted as passed
    assert len(r["results"]) == 4


# ------------------------------------------------------------------------------------------------ Elmer (experimental, gated)
def test_elmer_sif_is_well_formed_and_validated(tmp_path):
    from coupling.adapters import elmer
    f = elmer.write_sif(str(tmp_path / "c.sif"), str(tmp_path / "meshdir"), 2.5, {1: 100.0, 2: 0.0}, flux={3: 50.0}, source_w_m3=7.0)
    t = open(f).read()
    assert 'Procedure = "HeatSolve" "HeatSolver"' in t and "Heat Conductivity = 2.5" in t and "Heat Source = 7" in t and "Coordinate Scaling = 0.001" in t
    assert t.count("Boundary Condition ") == 3 and "Temperature = 100" in t and "Heat Flux = 50" in t and "Target Boundaries(1) = 3" in t
    with pytest.raises(elmer.ElmerError):
        elmer.write_sif(str(tmp_path / "d.sif"), "m", 1.0, {})


def test_elmer_is_reported_unavailable_when_missing(monkeypatch):
    from coupling.adapters import elmer
    monkeypatch.setenv("PATH", "/nonexistent")
    monkeypatch.delenv("ELMER_HOME", raising=False)
    assert elmer.find_elmer() is None and elmer.available() is False
    assert elmer.selftest()["skipped"] is True
    with pytest.raises(elmer.ElmerError):
        elmer.solve_heat("x.msh", 1.0, {1: 0.0})


def test_elmer_known_answer_bar_when_installed():
    from coupling.adapters import elmer
    if not elmer.find_elmer():
        pytest.skip("Elmer not installed - this path has never been run by the developers; the Actions job runs it")
    r = elmer.selftest()
    assert r["ok"], r
