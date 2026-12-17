"""Elmer FEM (steady heat conduction) - EXPERIMENTAL, gated by its own known-answer self-test.

STATUS: written WITHOUT a runnable Elmer (the Ubuntu archive has no elmerfem package; the Elmer PPA is not reachable from the development sandbox),
so nothing here has run against a real ElmerSolver yet.  The pure parts (SIF text, error handling, binary discovery) are unit-tested; the solve
path is exercised by `selftest()`, which the GitHub Actions job runs after installing the Elmer PPA (non-blocking step).  Until that self-test
passes on a machine, `available()` returns False and /coupling-status reports Elmer as experimental - never trust an Elmer number from a
machine where the self-test has not passed.

What it does: tetrahedral mesh from gmsh (msh2) -> ElmerGrid 14 2 -> ElmerSolver with HeatSolve (Dirichlet temperature on named boundaries,
optional normal heat flux, heat source) -> nodal temperature read from the VTU result.  Units: mm, W, K  (conductivity in W/(m K) is converted).
It is a thermal solver for the coupling layer (e.g. conjugate heat transfer with OpenFOAM); structural work stays on Code_Aster.
"""
import glob
import os
import shutil
import subprocess
import tempfile

import numpy as np

SOLVER_TIMEOUT_S = float(os.environ.get("ELMER_TIMEOUT_S", "300"))


class ElmerError(RuntimeError):
    pass


def find_elmer():
    """-> (ElmerSolver, ElmerGrid) paths or None.  ELMER_HOME/bin is searched first, then PATH."""
    home = os.environ.get("ELMER_HOME")
    out = []
    for exe in ("ElmerSolver", "ElmerGrid"):
        p = shutil.which(exe, path=os.path.join(home, "bin") if home else None) or shutil.which(exe)
        if not p:
            return None
        out.append(p)
    return tuple(out)


_PASSED = {}


def available():
    """True only when the binaries exist AND the known-answer self-test has passed in this process (cached)."""
    b = find_elmer()
    if not b:
        return False
    if b not in _PASSED:
        _PASSED[b] = bool(selftest().get("ok"))
    return _PASSED[b]


def write_sif(path, mesh_dir, conductivity_w_mk, dirichlet, flux=None, source_w_m3=0.0, result_name="case"):
    """Steady heat-conduction case file.  dirichlet: {boundary_id: T_celsius}; flux: {boundary_id: W/m^2 INTO the body}.
    Elmer works in SI: the mesh is scaled by 1e-3 (mm -> m) with `Coordinate Scaling`."""
    flux = flux or {}
    lines = [
        "Header", f'  CHECK KEYWORDS Warn', f'  Mesh DB "." "{os.path.basename(mesh_dir)}"', "End", "",
        "Simulation", "  Max Output Level = 4", "  Coordinate System = Cartesian", "  Coordinate Mapping(3) = 1 2 3", "  Coordinate Scaling = 0.001",
        "  Simulation Type = Steady state", "  Steady State Max Iterations = 1", "  Output Intervals = 1", "End", "",
        "Body 1", "  Target Bodies(1) = 1", "  Equation = 1", "  Material = 1", "  Body Force = 1", "End", "",
        "Equation 1", "  Active Solvers(2) = 1 2", "End", "",
        "Solver 1", "  Equation = Heat Equation", '  Procedure = "HeatSolve" "HeatSolver"', "  Variable = Temperature", "  Exec Solver = Always",
        "  Stabilize = True", "  Optimize Bandwidth = True", "  Steady State Convergence Tolerance = 1.0e-8",
        '  Linear System Solver = Direct', '  Linear System Direct Method = Umfpack', "End", "",
        "Solver 2", "  Exec Solver = After Simulation", "  Equation = ResultOutput", '  Procedure = "ResultOutputSolve" "ResultOutputSolver"',
        f'  Output File Name = "{result_name}"', "  Vtu Format = Logical True", "  Save Geometry Ids = Logical True", "End", "",
        "Material 1", f"  Heat Conductivity = {float(conductivity_w_mk):.10g}", "End", "",
        "Body Force 1", f"  Heat Source = {float(source_w_m3):.10g}", "End", ""]
    n = 0
    for bid, t in sorted(dirichlet.items()):
        n += 1
        lines += [f"Boundary Condition {n}", f"  Target Boundaries(1) = {int(bid)}", f"  Temperature = {float(t):.10g}", "End", ""]
    for bid, q in sorted(flux.items()):
        n += 1
        lines += [f"Boundary Condition {n}", f"  Target Boundaries(1) = {int(bid)}", f"  Heat Flux = {float(q):.10g}", "End", ""]
    if not dirichlet:
        raise ElmerError("a steady heat problem needs at least one fixed-temperature boundary")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


def _run(cmd, cwd, timeout):
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ElmerError(f"{os.path.basename(cmd[0])} timed out after {timeout:.0f} s")
    if r.returncode != 0:
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-8:])
        raise ElmerError(f"{os.path.basename(cmd[0])} exited with {r.returncode}: {tail[:600]}")
    return r.stdout


def solve_heat(msh_path, conductivity_w_mk, dirichlet, flux=None, source_w_m3=0.0, workdir=None, timeout_s=None):
    """msh_path: gmsh msh v2 (physical surface ids = boundary ids, physical volume id 1).  -> {"xyz_mm": (n,3), "T_c": (n,), "seconds": s}"""
    import time
    b = find_elmer()
    if not b:
        raise ElmerError("ElmerSolver / ElmerGrid not found (install Elmer, or set ELMER_HOME)")
    solver, grid = b
    work = workdir or tempfile.mkdtemp(prefix="elmer_")
    t0 = time.time()
    shutil.copy(msh_path, os.path.join(work, "mesh.msh"))
    _run([grid, "14", "2", "mesh.msh", "-out", "meshdir", "-autoclean"], work, timeout_s or SOLVER_TIMEOUT_S)
    sif = write_sif(os.path.join(work, "case.sif"), os.path.join(work, "meshdir"), conductivity_w_mk, dirichlet, flux, source_w_m3)
    with open(os.path.join(work, "ELMERSOLVER_STARTINFO"), "w") as f:
        f.write(os.path.basename(sif) + "\n")
    out = _run([solver, os.path.basename(sif)], work, timeout_s or SOLVER_TIMEOUT_S)
    if "ELMER SOLVER FINISHED" not in out.upper().replace("\n", " ") and "FINISHED" not in out.upper():
        raise ElmerError("ElmerSolver did not report a finished run: " + out.strip()[-300:])
    vtus = sorted(glob.glob(os.path.join(work, "**", "*.vtu"), recursive=True))
    if not vtus:
        raise ElmerError("ElmerSolver produced no VTU result")
    import meshio
    m = meshio.read(vtus[-1])
    key = next((k for k in m.point_data if k.lower().startswith("temperature")), None)
    if key is None:
        raise ElmerError(f"no temperature in the result (fields: {sorted(m.point_data)})")
    return {"xyz_mm": np.asarray(m.points, float) * 1000.0 if np.abs(m.points).max() < 1.0 else np.asarray(m.points, float),
            "T_c": np.asarray(m.point_data[key], float).ravel(), "seconds": round(time.time() - t0, 2)}


def _bar_msh(path, L=100.0, a=10.0, size=5.0):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.model.add("bar")
        gmsh.model.occ.addBox(0, 0, 0, L, a, a)
        gmsh.model.occ.synchronize()
        faces = gmsh.model.getEntities(2)
        for _, tag in faces:
            com = gmsh.model.occ.getCenterOfMass(2, tag)
            if abs(com[0]) < 1e-6:
                gmsh.model.addPhysicalGroup(2, [tag], 1)
            elif abs(com[0] - L) < 1e-6:
                gmsh.model.addPhysicalGroup(2, [tag], 2)
        gmsh.model.addPhysicalGroup(3, [t for _, t in gmsh.model.getEntities(3)], 1)
        gmsh.model.mesh.generate(3)
        gmsh.write(path)
    finally:
        gmsh.finalize()
    return path


def selftest(tol_c=0.5):
    """Bar 100 x 10 x 10 mm, k = 1 W/(m K), T = 100 C at x = 0 and 0 C at x = 100: T(x) = 100 - x everywhere (no sideways flux)."""
    if not find_elmer():
        return {"ok": False, "skipped": True, "reason": "ElmerSolver / ElmerGrid not found"}
    work = tempfile.mkdtemp(prefix="elmer_selftest_")
    try:
        msh = _bar_msh(os.path.join(work, "bar.msh"))
        r = solve_heat(msh, 1.0, {1: 100.0, 2: 0.0}, workdir=work)
        err = float(np.abs(r["T_c"] - (100.0 - r["xyz_mm"][:, 0])).max())
        return {"ok": bool(err < tol_c), "max_error_c": err, "nodes": int(len(r["T_c"])), "seconds": r["seconds"]}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
