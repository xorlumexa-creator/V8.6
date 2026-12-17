"""analysis_service/aster_engine.py - the Code_Aster back end.

Pure tests (mesh writer, element ordering, error parsing, input validation) always run.  The known-answer solves (cantilever, Euler column,
heat-flux bar, restrained expansion) need `run_aster` (ASTER_BIN, or conda-forge `code-aster` on PATH) and skip themselves otherwise.
No gmsh needed: a structured 10-node-tet box is built here with numpy."""
import itertools
import math
import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis_service"))
import aster_engine as AE   # noqa: E402

needs_aster = pytest.mark.skipif(AE.find_aster() is None, reason="Code_Aster (run_aster) not installed: set ASTER_BIN")


def box_tet10(dx, dy, dz, nx, ny, nz):
    """Structured quadratic tet mesh of a box: each hex cut into 6 Kuhn tets; nodes live on a doubled grid so mid-edge nodes are exact.
    Returns node_xyz {id: xyz}, conn (n, 10) in gmsh order (4 corners, then edges 0-1, 1-2, 2-0, 0-3, 3-2, 3-1)."""
    gx, gy, gz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
    nid = lambda i, j, k: 1 + i + gx * (j + gy * k)
    xyz = {nid(i, j, k): (i * dx / (2 * nx), j * dy / (2 * ny), k * dz / (2 * nz)) for k in range(gz) for j in range(gy) for i in range(gx)}
    conn = []
    for i, j, k in itertools.product(range(nx), range(ny), range(nz)):
        for perm in itertools.permutations(range(3)):
            p = [np.array([2 * i, 2 * j, 2 * k])]
            for ax in perm:
                q = p[-1].copy()
                q[ax] += 2
                p.append(q)
            vol = np.linalg.det(np.array([p[1] - p[0], p[2] - p[0], p[3] - p[0]], float))
            if vol < 0:
                p[1], p[2] = p[2], p[1]
            mid = lambda a, b: (p[a] + p[b]) // 2
            pts = p + [mid(0, 1), mid(1, 2), mid(2, 0), mid(0, 3), mid(3, 2), mid(3, 1)]
            conn.append([nid(*map(int, q)) for q in pts])
    return xyz, np.array(conn, int)


def face_tri6(xyz, conn, axis, value):
    """tri6 (gmsh order) of the tet faces lying in the plane coordinate[axis] == value."""
    out = []
    mids = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (2, 3): 8, (1, 3): 9}
    for c in conn:
        for a, b, d in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            if all(abs(xyz[int(c[v])][axis] - value) < 1e-9 for v in (a, b, d)):
                m = lambda u, v: c[mids[(min(u, v), max(u, v))]]
                out.append([c[a], c[b], c[d], m(a, b), m(b, d), m(d, a)])
    return np.array(out, int)


def nodes_on(xyz, axis, value):
    return {n for n, p in xyz.items() if abs(p[axis] - value) < 1e-9}


def _solve(**kw):
    return AE.solve_model(tempfile.mkdtemp(prefix="aster_t_"), **kw)


# ------------------------------------------------------------------------------------------------ pure
def test_tet10_order_swaps_the_last_two_midedge_nodes():
    c = np.arange(1, 11)[None, :]
    assert AE.tet10_gmsh_to_aster(c).tolist() == [[1, 2, 3, 4, 5, 6, 7, 8, 10, 9]]


def test_structured_box_has_positive_volume_and_right_counts():
    xyz, conn = box_tet10(10, 4, 2, 5, 2, 1)
    assert len(conn) == 5 * 2 * 1 * 6
    vol = 0.0
    for c in conn:
        p = np.array([xyz[int(n)] for n in c[:4]])
        v = np.linalg.det(p[1:] - p[0]) / 6
        assert v > 0
        vol += v
    assert vol == pytest.approx(10 * 4 * 2)


def test_write_mail_names_groups_and_line_width(tmp_path):
    xyz, conn = box_tet10(2, 2, 2, 1, 1, 1)
    used = np.unique(conn)
    ids = AE.write_mail(str(tmp_path / "m.mail"), used, [xyz[int(n)] for n in used], conn,
                        {"FIX": nodes_on(xyz, 0, 0.0)}, {"F0": face_tri6(xyz, conn, 0, 2.0)})
    text = (tmp_path / "m.mail").read_text()
    assert list(ids) == [int(n) for n in used]
    for block in ("COOR_3D", "TETRA10", "TRIA6", "GROUP_MA NOM=VOL", "GROUP_MA NOM=F0", "GROUP_NO NOM=FIX"):
        assert block in text
    assert text.count("FINSF") == 7 and text.rstrip().endswith("FIN")
    assert max(len(l) for l in text.splitlines()) <= 80                    # the .mail format is fixed-width
    assert len([l for l in text.splitlines() if l.startswith("M") and l.split()[0][1:].isdigit()]) >= len(conn)


def test_group_name_longer_than_eight_characters_is_refused(tmp_path):
    xyz, conn = box_tet10(2, 2, 2, 1, 1, 1)
    used = np.unique(conn)
    with pytest.raises(ValueError):
        AE.write_mail(str(tmp_path / "m.mail"), used, [xyz[int(n)] for n in used], conn, {"TOO_LONG_NAME": [1]})


def test_error_block_of_a_mess_file_is_extracted():
    mess = ("  some output\n ╔════╗\n ║ <EXCEPTION> <FACTOR_10>                    ║\n ║                                           ║\n"
            " ║ La matrice est singulière.                ║\n ╚════╝\n more")
    msg = AE._mess_errors(mess)
    assert "FACTOR_10" in msg and "singuli" in msg


def test_find_aster_follows_aster_bin(tmp_path, monkeypatch):
    fake = tmp_path / "run_aster"
    fake.write_text("#!/bin/sh\necho fake\n")
    fake.chmod(0o755)
    monkeypatch.setenv("ASTER_BIN", str(fake))
    assert AE.find_aster() == str(fake)
    monkeypatch.setenv("ASTER_BIN", str(tmp_path / "nope"))
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.delenv("ASTER_PREFIX", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("ASTER_ENV", raising=False)
    assert AE.find_aster() is None
    assert "unavailable" in AE.version()


def test_inputs_are_validated_before_anything_runs():
    xyz, conn = box_tet10(10, 4, 4, 2, 1, 1)
    base = dict(node_xyz=xyz, conn=conn, E_mpa=70000.0, nu=0.33)
    with pytest.raises(AE.AsterError, match="singular"):
        _solve(**base, fixed_nodes=[], forces={})
    with pytest.raises(AE.AsterError, match="needs a load"):
        _solve(**base, fixed_nodes=nodes_on(xyz, 0, 0.0), forces={}, analysis="buckling")
    with pytest.raises(AE.AsterError, match="thermal data"):
        _solve(**base, fixed_nodes=nodes_on(xyz, 0, 0.0), forces={}, analysis="thermal")
    with pytest.raises(AE.AsterError, match="unknown analysis"):
        _solve(**base, fixed_nodes=nodes_on(xyz, 0, 0.0), forces={}, analysis="modal")


# ------------------------------------------------------------------------------------------------ real Code_Aster
@needs_aster
def test_cantilever_matches_beam_theory_and_reactions_balance():
    L, b, h, E, F = 100.0, 20.0, 10.0, 70000.0, 100.0
    xyz, conn = box_tet10(L, b, h, 20, 4, 2)
    tip = nodes_on(xyz, 0, L)
    forces = {n: (0.0, 0.0, -F / len(tip)) for n in tip}
    r = _solve(node_xyz=xyz, conn=conn, fixed_nodes=nodes_on(xyz, 0, 0.0), forces=forces, E_mpa=E, nu=0.33)
    I = b * h ** 3 / 12
    defl = max(-d[2] for d in r["DISP"].values())
    assert defl / (F * L ** 3 / (3 * E * I)) == pytest.approx(1.0, abs=0.04)
    assert r["reaction_total"][2] == pytest.approx(F, rel=1e-6)          # support reaction balances the load (and has the supports' sign)
    assert abs(r["reaction_total"][0]) < 1e-6 and abs(r["reaction_total"][1]) < 1e-6
    mid_x = [abs(s[0]) for n, s in r["STRESS"].items() if abs(xyz[n][0] - L / 2) < 1e-9]       # bending stress at mid-span (the clamp is a singularity)
    assert max(mid_x) == pytest.approx(F * (L / 2) * (h / 2) / I, rel=0.08)
    assert r["alarms"] >= 0 and r["timing"]["wall_s"] > 0
    # the service order of the shear components is XX YY ZZ XY YZ ZX; a pure bending field has tiny YZ and ZX
    mid = [s for n, s in r["STRESS"].items() if abs(xyz[n][0] - L / 2) < 1e-6]
    assert max(abs(s[4]) for s in mid) < 0.5 * max(abs(s[3]) for s in mid) + 1e-6


@needs_aster
def test_euler_column_buckling_factor():
    E, nu, F, L, b = 70000.0, 0.33, 100.0, 200.0, 10.0
    xyz, conn = box_tet10(L, b, b, 40, 2, 2)
    free = nodes_on(xyz, 0, L)
    forces = {n: (-F / len(free), 0.0, 0.0) for n in free}
    r = _solve(node_xyz=xyz, conn=conn, fixed_nodes=nodes_on(xyz, 0, 0.0), forces=forces, E_mpa=E, nu=nu, analysis="buckling", buckle_modes=2)
    theory = math.pi ** 2 * E * (b ** 4 / 12) / (2 * L) ** 2 / F
    pos = sorted(f for f in r["buckling"]["factors"] if f > 0)
    assert pos[0] / theory == pytest.approx(1.0, abs=0.12)
    assert pos[1] / pos[0] == pytest.approx(1.0, abs=0.02)               # square section: two equal bending modes
    assert r["buckling"]["shapes"].shape[0] == len(r["buckling"]["factors"])


@needs_aster
def test_heat_input_has_the_right_sign_and_size():
    L, b, k, P_mw = 100.0, 10.0, 167.0, 5000.0                          # 5 W into the end face, 0 C at the other end
    xyz, conn = box_tet10(L, b, b, 20, 2, 2)
    r = _solve(node_xyz=xyz, conn=conn, fixed_nodes=nodes_on(xyz, 0, 0.0), forces={}, E_mpa=70000.0, nu=0.33, analysis="thermal",
               thermal={"k_w_mk": k, "alpha_per_c": 23.6e-6, "t_ref_c": 20.0, "temps": {n: 0.0 for n in nodes_on(xyz, 0, 0.0)},
                        "flux_faces": [(face_tri6(xyz, conn, 0, L), P_mw)]})
    t_end = np.mean([r["NDTEMP"][n][0] for n in nodes_on(xyz, 0, L)])
    assert t_end == pytest.approx(P_mw * L / (k * b * b), rel=0.01)      # positive: heat INPUT warms the body
    mid = [t[0] for n, t in r["NDTEMP"].items() if abs(xyz[n][0] - L / 2) < 1e-9]
    assert np.mean(mid) == pytest.approx(t_end / 2, rel=0.01)


@needs_aster
@pytest.mark.parametrize("nu,ratio", [(0.0, 1.0), (0.33, 1.033)])
def test_fully_restrained_bar_thermal_stress(nu, ratio):
    L, E, alpha = 100.0, 70000.0, 23.6e-6
    xyz, conn = box_tet10(L, 10.0, 10.0, 20, 2, 2)
    ends = nodes_on(xyz, 0, 0.0) | nodes_on(xyz, 0, L)
    r = _solve(node_xyz=xyz, conn=conn, fixed_nodes=ends, forces={}, E_mpa=E, nu=nu, analysis="thermal",
               thermal={"k_w_mk": 167.0, "alpha_per_c": alpha, "t_ref_c": 20.0, "temps": {n: 120.0 for n in xyz}, "flux_faces": []})
    mid = [s[0] for n, s in r["STRESS"].items() if abs(xyz[n][0] - L / 2) < 1e-9]
    assert np.mean(mid) / (-E * alpha * 100.0) == pytest.approx(ratio, abs=0.02)


@needs_aster
def test_a_solver_failure_comes_back_as_a_readable_error():
    xyz, conn = box_tet10(10, 4, 4, 2, 1, 1)
    # nothing is clamped in a way that holds the body: only one node fixed -> rigid-body modes -> singular matrix
    one = {min(xyz)}
    with pytest.raises(AE.AsterError) as e:
        _solve(node_xyz=xyz, conn=conn, fixed_nodes=one, forces={max(xyz): (0.0, 0.0, -1.0)}, E_mpa=70000.0, nu=0.33)
    assert e.value.stage == "solve" and len(str(e.value)) > 20
