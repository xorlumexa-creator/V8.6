"""SU2 aerodynamic solver path (external flow around the part): compressible and incompressible, Euler or RANS (Spalart-Allmaras).

STL -> (rotate so the flow runs along +x) -> gmsh volume mesh (tunnel box, size field around the part) -> SU2 config -> SU2_CFD ->
history.csv + surface_flow.csv -> per-triangle forces on the wall, in the SAME format as the OpenFOAM path
(cx, cy, cz [mm], area [mm2], tx, ty, tz [MPa: force on the part per area], p [Pa], shear along the flow [Pa]).
Why a second CFD solver: SU2's density-based and pressure-based solvers with Roe/FDS/JST fluxes, limiters and wall functions
are made for aerodynamics (wings, airfoils, fuselages, transonic flow); OpenFOAM stays the choice for bluff bodies and low-speed flow.
"""
import csv
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time

import numpy as np

import foam_case as FC

try:
    from scipy.spatial import cKDTree
except Exception:                                                 # pragma: no cover
    cKDTree = None

GAS = {"gamma": 1.4, "R": 287.058}
QUALITY = {"coarse": {"h_wall": 1 / 28, "h_far": 1 / 3, "iter": 900}, "medium": {"h_wall": 1 / 50, "h_far": 1 / 4, "iter": 1400},
           "fine": {"h_wall": 1 / 80, "h_far": 1 / 5, "iter": 2200}}      # wall cell size = fraction of the MIDDLE bounding-box extent (the chord of a wing)


def su2_binary():
    return os.environ.get("SU2_BIN") or shutil.which("SU2_CFD") or next((p for p in ("/opt/su2/bin/SU2_CFD", "/usr/local/bin/SU2_CFD") if os.path.exists(p)), None)


def status():
    b = su2_binary()
    return {"available": bool(b), "binary": b}


def rotation_to_x(axis, sign):
    """Proper rotation that maps the flow direction (axis, sign) onto +x."""
    if axis == 0:
        return np.eye(3) if sign > 0 else np.array([[-1.0, 0, 0], [0, -1, 0], [0, 0, 1]])
    if axis == 1:
        t = math.radians(-90 if sign > 0 else 90)
        return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.0]])
    t = math.radians(90 if sign > 0 else -90)
    return np.array([[math.cos(t), 0, math.sin(t)], [0, 1.0, 0], [-math.sin(t), 0, math.cos(t)]])


def tilt_rotation(aoa_deg, yaw_deg):
    """Rotation Q that maps the relative wind (cos a cos b, sin b, sin a cos b) onto +x. Applying it to the part keeps the free stream
    along +x (a consistent tunnel) while the part meets the flow at the requested angle of attack / sideslip."""
    a, b = math.radians(aoa_deg), math.radians(yaw_deg)
    v = np.array([math.cos(a) * math.cos(b), math.sin(b), math.sin(a) * math.cos(b)])
    e = np.array([1.0, 0, 0])
    k = np.cross(v, e)
    s_, c_ = float(np.linalg.norm(k)), float(v @ e)
    if s_ < 1e-12:
        return np.eye(3)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c_) / s_ ** 2)


def resolve(spec):
    s = dict(spec or {})
    fl = s.get("fluid", "air")
    if isinstance(fl, dict):
        rho, nu = float(fl["rho"]), float(fl["nu"])
    elif fl in FC.FLUIDS:
        rho, nu = FC.FLUIDS[fl]["rho"], FC.FLUIDS[fl]["nu"]
    else:
        raise ValueError("fluid must be 'air', 'water' or {'rho':..,'nu':..}")
    U = float(s.get("velocity_ms", 0))
    if U <= 0:
        raise ValueError("velocity_ms must be > 0")
    T = float(s.get("temperature_k", 288.15))
    a = math.sqrt(GAS["gamma"] * GAS["R"] * T)
    mach = U / a if rho < 10 else 0.0
    q = s.get("quality", "coarse")
    if q not in QUALITY:
        raise ValueError(f"quality must be one of {sorted(QUALITY)}")
    axis, sign = FC.parse_direction(s.get("direction", "+x"))
    regime = s.get("regime", "auto")
    if regime == "auto":
        regime = "compressible" if mach >= 0.3 else "incompressible"
    if regime == "compressible" and rho > 10:
        raise ValueError("compressible regime is for gases; use incompressible for water")
    physics = s.get("physics", "euler")
    if physics not in ("euler", "rans"):
        raise ValueError("physics must be euler or rans")
    return {"rho": rho, "nu": nu, "mu": rho * nu, "U": U, "T": T, "p_inf": float(s.get("pressure_pa", 101325.0)), "mach": mach, "a": a, "quality": q,
            "axis": axis, "sign": sign, "regime": regime, "physics": physics, "aoa": float(s.get("aoa_deg", 0.0)), "yaw": float(s.get("yaw_deg", 0.0)),
            "n_iter": int(s.get("max_iterations") or QUALITY[q]["iter"]), "n_procs": max(1, int(s.get("n_procs", 1))), "units": s.get("units", "mm"),
            "ref_area_m2": s.get("ref_area_m2"), "ref_length_m": s.get("ref_length_m")}


# ------------------------------------------------------------------------------------------------ mesh
def build_mesh(work, tris_m, r):
    """tris_m: (n,3,3) triangles in the flow-aligned frame (metres). Writes mesh.su2. Returns wall geometry + stats."""
    import gmsh
    L = float(np.ptp(tris_m.reshape(-1, 3), axis=0).max())
    lo, hi = tris_m.reshape(-1, 3).min(0), tris_m.reshape(-1, 3).max(0)
    c = (lo + hi) / 2
    up, down, half = 4.0 * L, 7.0 * L, 4.5 * L
    bmin = np.array([lo[0] - up, c[1] - half, c[2] - half])
    bmax = np.array([hi[0] + down, c[1] + half, c[2] + half])
    q = QUALITY[r["quality"]]
    Lmid = float(np.sort(hi - lo)[1])                                   # chord for a wing, width for a plate: what the wall cells must resolve
    h0, hf = q["h_wall"] * Lmid, q["h_far"] * L * 3.0
    stl = os.path.join(work, "part_aligned.stl")
    FC.write_ascii_stl(stl, tris_m, "part")
    gmsh.initialize(interruptible=False)               # no signal handler: this runs on a worker thread, not the main one
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.merge(stl)
        gmsh.model.mesh.classifySurfaces(math.radians(35), True, True, math.pi)
        gmsh.model.mesh.createGeometry()
        body = [s[1] for s in gmsh.model.getEntities(2)]
        g = gmsh.model.geo
        P = {}
        k = 10000
        for i, (x, y, z) in enumerate([(a, b, c_) for c_ in (bmin[2], bmax[2]) for b in (bmin[1], bmax[1]) for a in (bmin[0], bmax[0])]):
            P[i] = g.addPoint(x, y, z, hf, k + i)
        # box: points 0..7 = (x0y0z0, x1y0z0, x0y1z0, x1y1z0, x0y0z1, x1y0z1, x0y1z1, x1y1z1)
        L_ = {}
        for n, (a, b) in enumerate([(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (3, 7), (2, 6)]):
            L_[n] = g.addLine(P[a], P[b], 11000 + n)
        faces = {"zmin": [0, 1, 2, 3], "zmax": [4, 5, 6, 7], "ymin": [0, 9, 4, 8], "ymax": [2, 10, 6, 11], "xmin": [3, 11, 7, 8], "xmax": [1, 10, 5, 9]}
        sg = {"zmin": [1, 1, 1, 1], "zmax": [1, 1, 1, 1], "ymin": [1, 1, -1, -1], "ymax": [-1, 1, 1, -1], "xmin": [-1, -1, 1, 1], "xmax": [1, 1, -1, -1]}
        surf = {}
        for i, (name, ids) in enumerate(faces.items()):
            # orientation is fixed up below by letting gmsh reorient the surface loop
            loop = g.addCurveLoop([int(ids[j] if True else 0) + 11000 if False else 11000 + ids[j] for j in range(4)], 12000 + i, reorient=True)
            surf[name] = g.addPlaneSurface([loop], 13000 + i)
        box_loop = g.addSurfaceLoop(list(surf.values()), 14000)
        body_loop = g.addSurfaceLoop(body, 14001)
        vol = g.addVolume([box_loop, body_loop], 15000)
        g.synchronize()
        gmsh.model.addPhysicalGroup(2, body, 1, "wall")
        gmsh.model.addPhysicalGroup(2, [surf["xmin"]], 2, "inlet")
        gmsh.model.addPhysicalGroup(2, [surf["xmax"]], 3, "outlet")
        gmsh.model.addPhysicalGroup(2, [surf[n] for n in ("ymin", "ymax", "zmin", "zmax")], 4, "sides")
        gmsh.model.addPhysicalGroup(3, [vol], 5, "fluid")
        gmsh.model.mesh.field.add("Distance", 1)
        gmsh.model.mesh.field.setNumbers(1, "SurfacesList", body)
        gmsh.model.mesh.field.setNumber(1, "Sampling", 120)
        gmsh.model.mesh.field.add("Threshold", 2)
        gmsh.model.mesh.field.setNumber(2, "InField", 1)
        gmsh.model.mesh.field.setNumber(2, "SizeMin", h0)
        gmsh.model.mesh.field.setNumber(2, "SizeMax", hf)
        gmsh.model.mesh.field.setNumber(2, "DistMin", 2.0 * h0)                  # fine cells only in a thin shell, then grow
        gmsh.model.mesh.field.setNumber(2, "DistMax", 1.5 * L)
        gmsh.model.mesh.field.setAsBackgroundMesh(2)
        for opt in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints"):
            gmsh.option.setNumber(opt, 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)               # refine leading/trailing edges and tips
        gmsh.option.setNumber("Mesh.MeshSizeMin", h0 / 5)
        gmsh.option.setNumber("Mesh.MeshSizeMax", hf)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.model.mesh.generate(3)
        # wall triangles with their normal pointing INTO the fluid, from the adjacent tetrahedron
        nt, nc, _ = gmsh.model.mesh.getNodes()
        tag2i = {int(t): i for i, t in enumerate(nt)}
        X = np.asarray(nc, float).reshape(-1, 3)
        wall_tris = []
        for s in body:
            _, _, en = gmsh.model.mesh.getElements(2, s)
            for arr in en:
                wall_tris.append(np.array([tag2i[int(t)] for t in arr], int).reshape(-1, 3))
        W = np.concatenate(wall_tris)
        tet_types = gmsh.model.mesh.getElementsByType(4)
        T = np.array([tag2i[int(t)] for t in tet_types[1]], int).reshape(-1, 4)
        key = lambda a: tuple(sorted(a))
        face_tet = {}
        for ti, tt in enumerate(T):
            for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                face_tet[key(tt[list(f)])] = ti
        cen_t = X[T].mean(axis=1)
        A, B, C = X[W[:, 0]], X[W[:, 1]], X[W[:, 2]]
        nrm = np.cross(B - A, C - A)
        area = 0.5 * np.linalg.norm(nrm, axis=1)
        nh = nrm / np.maximum(2 * area, 1e-30)[:, None]
        cen = (A + B + C) / 3
        flip = missing = 0
        for i in range(len(W)):
            ti = face_tet.get(key(W[i]))
            if ti is None:
                missing += 1
            elif nh[i] @ (cen_t[ti] - cen[i]) < 0:
                nh[i] = -nh[i]
                flip += 1
        closure = float(np.linalg.norm((nh * area[:, None]).sum(axis=0)) / max(area.sum(), 1e-30))     # 0 for a consistently oriented closed surface
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.write(os.path.join(work, "mesh.su2"))
        n_tets = int(len(T))
        n_wall = int(len(W))
    finally:
        gmsh.finalize()
    return {"X": X, "W": W, "area": area, "n_into_fluid": nh, "centroid": cen, "tets": n_tets, "wall_triangles": n_wall,
            "nodes": int(len(X)), "missing_orient": missing, "closure": closure, "L": L, "L_mid": Lmid, "box_min": bmin, "box_max": bmax, "h_wall": h0}


# ------------------------------------------------------------------------------------------------ config
def write_cfg(path, r, L, aref, cofr, mesh_name="mesh.su2"):
    inc, euler = r["regime"] == "incompressible", r["physics"] == "euler"
    d = [1.0, 0.0, 0.0]                                       # the part is rotated for angle of attack / sideslip, the free stream stays on +x
    lines = ["% generated by Lumexa", f"SOLVER= {'INC_' if inc else ''}{'EULER' if euler else 'RANS'}"]
    if not euler:
        lines += ["KIND_TURB_MODEL= SA", "SA_OPTIONS= NONE"]
    lines += ["MATH_PROBLEM= DIRECT", "RESTART_SOL= NO"]
    if inc:
        lines += ["INC_DENSITY_MODEL= CONSTANT", f"INC_DENSITY_INIT= {r['rho']}", f"INC_VELOCITY_INIT= ( {r['U'] * d[0]:.8g}, {r['U'] * d[1]:.8g}, {r['U'] * d[2]:.8g} )",
                  "INC_ENERGY_EQUATION= NO", "INC_NONDIM= DIMENSIONAL", f"INC_DENSITY_REF= {r['rho']}", f"INC_VELOCITY_REF= {r['U']}",
                  "VISCOSITY_MODEL= CONSTANT_VISCOSITY", f"MU_CONSTANT= {r['mu']:.8g}", "FREESTREAM_TEMPERATURE= 288.15"]
    else:
        lines += [f"MACH_NUMBER= {r['mach']:.8g}", "AOA= 0.0", "SIDESLIP_ANGLE= 0.0", f"FREESTREAM_PRESSURE= {r['p_inf']}",
                  f"FREESTREAM_TEMPERATURE= {r['T']}", "FREESTREAM_OPTION= TEMPERATURE_FS", "INIT_OPTION= TD_CONDITIONS", "VISCOSITY_MODEL= SUTHERLAND",
                  "MU_REF= 1.716E-5", "MU_T_REF= 273.15", "SUTHERLAND_CONSTANT= 110.4", "REYNOLDS_LENGTH= " + str(L)]
        if not euler:
            lines += [f"REYNOLDS_NUMBER= {r['U'] * L / r['nu']:.8g}"]
    lines += [f"REF_ORIGIN_MOMENT_X= {cofr[0]:.8g}", f"REF_ORIGIN_MOMENT_Y= {cofr[1]:.8g}", f"REF_ORIGIN_MOMENT_Z= {cofr[2]:.8g}",
              f"REF_LENGTH= {L:.8g}", f"REF_AREA= {aref:.8g}"]
    if inc:
        lines += ["MARKER_EULER= ( wall )" if euler else "MARKER_HEATFLUX= ( wall, 0.0 )", "INC_INLET_TYPE= VELOCITY_INLET",
                  f"MARKER_INLET= ( inlet, 288.15, {r['U']}, {d[0]:.8g}, {d[1]:.8g}, {d[2]:.8g} )",
                  "INC_OUTLET_TYPE= PRESSURE_OUTLET", "MARKER_OUTLET= ( outlet, 0.0 )", "MARKER_SYM= ( sides )"]
    else:
        lines += ["MARKER_EULER= ( wall )" if euler else "MARKER_HEATFLUX= ( wall, 0.0 )", "MARKER_FAR= ( inlet, outlet, sides )"]
    if not euler:
        lines += ["MARKER_WALL_FUNCTIONS= ( wall, STANDARD_WALL_FUNCTION )"]
    lines += ["MARKER_PLOTTING= ( wall )", "MARKER_MONITORING= ( wall )",
              "NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES", "CFL_NUMBER= 5.0", "CFL_ADAPT= YES", "CFL_ADAPT_PARAM= ( 0.5, 1.2, 1.0, 50.0 )",
              "ITER= %d" % r["n_iter"], "LINEAR_SOLVER= FGMRES", "LINEAR_SOLVER_PREC= ILU", "LINEAR_SOLVER_ERROR= 1E-6", "LINEAR_SOLVER_ITER= 10",
              "CONV_NUM_METHOD_FLOW= " + ("FDS" if inc else "ROE"), "MUSCL_FLOW= YES", "SLOPE_LIMITER_FLOW= VENKATAKRISHNAN", "VENKAT_LIMITER_COEFF= 0.05",
              "TIME_DISCRE_FLOW= EULER_IMPLICIT"]
    if not euler:
        lines += ["CONV_NUM_METHOD_TURB= BOUNDED_SCALAR", "MUSCL_TURB= NO", "TIME_DISCRE_TURB= EULER_IMPLICIT"]
    lines += ["CONV_RESIDUAL_MINVAL= -8", "CONV_STARTITER= 20", "CONV_CAUCHY_ELEMS= 50", "CONV_CAUCHY_EPS= 1E-5",
              "CONV_FIELD= RMS_PRESSURE" if inc else "CONV_FIELD= RMS_DENSITY",
              f"MESH_FILENAME= {mesh_name}", "MESH_FORMAT= SU2", "OUTPUT_FILES= ( CSV, SURFACE_CSV )", "VOLUME_OUTPUT= ( COORDINATES, SOLUTION, PRIMITIVE )", "SCREEN_OUTPUT= ( INNER_ITER, RMS_PRESSURE, LIFT, DRAG )" if inc else
              "SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY, LIFT, DRAG )", "HISTORY_OUTPUT= ( ITER, RMS_RES, AERO_COEFF )", "WRT_PERFORMANCE= NO",
              "OUTPUT_WRT_FREQ= 100000", "TABULAR_FORMAT= CSV", "SURFACE_FILENAME= surface_flow", "CONV_FILENAME= history"]
    open(path, "w").write("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------------ run + post
def _read_csv(path):
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        head = [h.strip().strip('"') for h in next(rd)]
        rows = [[float(v) for v in row] for row in rd if row]
    return head, np.array(rows, float)


def run_su2(stl_bytes, spec, budget_s=1500.0, keep_dir=False):
    """Returns (result dict in the same shape as the OpenFOAM path, timings). Raises ValueError / RuntimeError with readable text."""
    t0 = time.time()
    b = su2_binary()
    if not b:
        raise RuntimeError("SU2_CFD not found (set SU2_BIN or install SU2)")
    r = resolve(spec)
    tris = FC.read_stl(stl_bytes) * (1e-3 if r["units"] == "mm" else 1.0)
    R = tilt_rotation(r["aoa"], r["yaw"]) @ rotation_to_x(r["axis"], r["sign"])
    tris_a = tris @ R.T
    warn = []
    work = tempfile.mkdtemp(prefix="su2_")
    try:
        try:
            m = build_mesh(work, tris_a, r)
        except Exception as e:
            raise ValueError(f"SU2 volume meshing failed ({type(e).__name__}: {str(e)[:200]}): the STL must be a closed, manifold solid")
        tm = {"mesh_s": round(time.time() - t0, 1)}
        L = float(r["ref_length_m"] or m["L"])
        aref_front = FC.projected_area(tris_a, 0)
        aref_plan = FC.projected_area(tris_a, 2)
        aref = float(r["ref_area_m2"] or aref_front)
        cofr = tris_a.reshape(-1, 3).mean(axis=0)
        write_cfg(os.path.join(work, "su2.cfg"), r, L, aref, cofr)
        st = time.time()
        cmd = [b, "su2.cfg"] if r["n_procs"] == 1 else ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(r["n_procs"]), b, "su2.cfg"]
        p = subprocess.Popen(cmd, cwd=work, stdout=open(os.path.join(work, "log.su2"), "w"), stderr=subprocess.STDOUT, start_new_session=True)
        timed_out = False
        try:
            p.wait(timeout=max(60.0, budget_s - (time.time() - t0) - 30))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            timed_out = True
        log = open(os.path.join(work, "log.su2"), errors="ignore").read()
        tm["solve_s"] = round(time.time() - st, 1)
        if not os.path.exists(os.path.join(work, "surface_flow.csv")):
            raise RuntimeError("SU2 produced no surface solution: " + re.sub(r"\s+", " ", log[-500:]))
        if timed_out:
            warn.append("time budget reached: SU2 results come from the last written solution and may not be converged")
        # history
        hh, hd = _read_csv(os.path.join(work, "history.csv"))
        col = {h: i for i, h in enumerate(hh)}
        pick = lambda name: next((hd[-1, col[k]] for k in col if k.lower() == name.lower()), None)
        su2_cl, su2_cd = pick("CL"), pick("CD")
        res_col = next((k for k in col if "rms" in k.lower() and any(t in k.lower() for t in ("[p]", "press", "rho", "dens"))), None)
        res0, res1 = (hd[min(len(hd) - 1, 5), col[res_col]], hd[-1, col[res_col]]) if res_col else (None, None)
        def _chg(name, floor):
            c_ = next((k for k in col if k.lower() == name.lower()), None)
            if c_ is None or len(hd) < 120:
                return None
            a_, b_ = hd[-1, col[c_]], hd[-101, col[c_]]
            return abs(a_ - b_) / max(abs(a_), floor) * 100.0
        chg = [v for v in (_chg("CL", 0.05), _chg("CD", 0.02)) if v is not None]
        coef_change = max(chg) if chg else None
        converged = bool(res_col and res1 is not None and (res1 - res0) < -4.0)
        if "Convergence criteria satisfied" in log or "All convergence criteria satisfied" in log:
            converged = True
        # surface solution at the wall points
        sh, sd = _read_csv(os.path.join(work, "surface_flow.csv"))
        sc = {h: i for i, h in enumerate(sh)}
        need = [k for k in ("x", "y", "z") if k not in sc]
        has_cons = all(k in sc for k in ("Density", "Momentum_x", "Momentum_y", "Momentum_z", "Energy"))
        if need or not ("Pressure_Coefficient" in sc or "Pressure" in sc or has_cons):
            raise RuntimeError(f"surface_flow.csv lacks pressure or coordinates (has {sh[:14]})")
        xyz_s = sd[:, [sc["x"], sc["y"], sc["z"]]]
        qinf = 0.5 * r["rho"] * r["U"] ** 2
        # gauge pressure in Pa: from Cp when SU2 writes it, else Pressure minus the reference (outlet 0 for incompressible, p_inf for compressible)
        if "Pressure_Coefficient" in sc:
            p_node = sd[:, sc["Pressure_Coefficient"]] * qinf
        elif "Pressure" in sc:
            p_node = sd[:, sc["Pressure"]] - (0.0 if r["regime"] == "incompressible" else r["p_inf"])
        else:                                                    # compressible solver writes conservative variables in SI units
            rho_n = sd[:, sc["Density"]]
            mom = sd[:, [sc["Momentum_x"], sc["Momentum_y"], sc["Momentum_z"]]]
            p_node = (GAS["gamma"] - 1.0) * (sd[:, sc["Energy"]] - 0.5 * (mom ** 2).sum(axis=1) / rho_n) - r["p_inf"]
        fric = [next((k for k in sc if k.lower().startswith("skin_friction") and k.lower().endswith(ax)), None) for ax in ("_x", "_y", "_z")]
        if all(fric):
            tau_node = sd[:, [sc[k] for k in fric]]
            if all(("coefficient" in k.lower()) for k in fric):
                tau_node = tau_node * qinf
        else:
            tau_node = np.zeros((len(sd), 3))
            if r["physics"] == "rans":
                warn.append("SU2 wrote no skin-friction columns: friction drag is not included in the loads")
        X, W = m["X"], m["W"]
        _, nn = cKDTree(xyz_s).query(X[W])                                      # each triangle corner -> nearest SU2 surface point
        gap = np.linalg.norm(xyz_s[nn] - X[W], axis=2)
        if float(gap.max()) > 1e-3 * L:
            warn.append(f"SU2 surface points differ from the mesh wall by up to {float(gap.max()) * 1000:.3f} mm")
        p_tri = p_node[nn].mean(axis=1)                                         # gauge pressure, Pa
        tau_tri = tau_node[nn].mean(axis=1)                                     # wall shear traction, Pa (vector)
        n_f, area, cen = m["n_into_fluid"], m["area"], m["centroid"]
        trac = -p_tri[:, None] * n_f + tau_tri                                  # force on the part per area, Pa (aligned frame)
        F = trac * area[:, None]
        Ft = F.sum(axis=0)
        Fp_sum = (-p_tri[:, None] * n_f * area[:, None]).sum(axis=0)           # pressure part, aligned frame
        Fv_sum = (tau_tri * area[:, None]).sum(axis=0)                           # friction part
        mom = np.cross(cen - cofr, F).sum(axis=0)
        fd, lift_dir, side_dir = np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0])      # aligned frame: drag +x, lift +z, side +y
        drag, lift, side = float(Ft @ fd), float(Ft @ lift_dir), float(Ft @ side_dir)
        # back to the original frame
        Rt = R.T
        shear_flow = (tau_tri @ fd)
        surf = np.hstack([(cen @ Rt.T) * 1000.0, (area * 1e6)[:, None], (trac @ Rt.T) * 1e-6, p_tri[:, None], shear_flow[:, None]]).astype(np.float32)
        net_orig = Ft @ Rt.T
        if su2_cd is not None and abs(su2_cd) > 1e-9 and abs(drag / (qinf * aref) - su2_cd) / abs(su2_cd) > 0.08:
            warn.append(f"integrated drag coefficient {drag / (qinf * aref):.4f} differs from SU2's own {su2_cd:.4f} by more than 8%")
        if r["physics"] == "euler":
            warn.append("Euler (inviscid): pressure loads, lift and Cp are reliable for attached flow. Drag is indicative only (numerical drag, no friction).")
        if r["physics"] == "rans":
            warn.append("EXPERIMENTAL: RANS (Spalart-Allmaras, wall functions, tetrahedral mesh without prism layers) was not accurate in validation "
                        "(incompressible aspect-ratio-4 wing: lift about 50% low and not converged). Use physics 'euler' for loads and lift; do not rely on this run.")
        if m["missing_orient"] or m["closure"] > 1e-3:
            warn.append(f"wall orientation check: {m['missing_orient']} triangles without a fluid neighbour, closure {m['closure']:.2e}: loads may be wrong")
        if not converged and (coef_change is None or coef_change > 2.0):
            warn.append("SU2 not converged: lift/drag still changing" + ("" if coef_change is None else f" ({coef_change:.1f}% over the last 100 iterations)") + "; raise max_iterations")
        pmax_i = int(np.argmax(p_tri))
        info = {"rho": r["rho"], "nu": r["nu"], "U": r["U"], "Re": r["U"] * L / r["nu"], "mach": r["mach"], "regime": r["regime"], "physics": r["physics"],
                "turbulence": "SA" if r["physics"] == "rans" else "inviscid", "A_ref_m2": aref, "A_frontal_m2": aref_front, "A_planform_m2": aref_plan,
                "L_ref_m": L, "q_dyn_pa": qinf, "flow_dir": [float(v) for v in (fd @ R)], "aoa_deg": r["aoa"], "yaw_deg": r["yaw"], "quality": r["quality"],
                "n_iter": r["n_iter"], "scale_to_m": 1e-3 if r["units"] == "mm" else 1.0, "solver": "su2"}
        flow_dir_orig = R.T @ fd
        lift_orig, side_orig = R.T @ lift_dir, R.T @ side_dir
        summary = {"solver": "su2", "wall_faces": int(len(W)), "force_total_n": [float(v) for v in net_orig], "force_pressure_n": [float(v) for v in (Fp_sum @ Rt.T)], "force_viscous_n": [float(v) for v in (Fv_sum @ Rt.T)],
                   "drag_pressure_n": float(Fp_sum @ fd), "drag_viscous_n": float(Fv_sum @ fd), "drag_n": drag, "lift_n": lift, "side_n": side,
                   "lift_dir": [float(v) for v in lift_orig], "Cd": drag / (qinf * aref), "Cl": lift / (qinf * aref),
                   "CL_planform": lift / (qinf * aref_plan) if aref_plan > 0 else None, "q_dyn_pa": qinf, "A_ref_m2": aref,
                   "moment_total_nm": [float(v) for v in (mom @ Rt.T)], "moment_about_m": [float(v) for v in (cofr @ Rt.T)],
                   "p_max_pa": float(p_tri.max()), "p_min_pa": float(p_tri.min()), "cp_max": float(p_tri.max() / qinf), "cp_min": float(p_tri.min() / qinf),
                   "p_max_at_mm": [float(v) for v in (cen[pmax_i] @ Rt.T) * 1000.0], "wall_area_m2": float(area.sum()),
                   "physics_validated": r["physics"] == "euler", "su2_CL": su2_cl, "su2_CD": su2_cd, "converged": converged, "iterations": int(hd.shape[0]), "timed_out": timed_out,
                   "residual_start": res0, "residual_end": res1, "drag_change_last_write_pct": None if coef_change is None else round(float(coef_change), 3), "force_flow_dir": [float(v) for v in flow_dir_orig]}
        tm["total_s"] = round(time.time() - t0, 1)
        out = {"summary": summary, "flow": info, "mesh": {"cells": m["tets"], "nodes": m["nodes"], "wall_faces": m["wall_triangles"], "ok": True,
                                                         "max_non_orthogonality": None, "max_skewness": None, "quality": r["quality"], "layers": False},
               "geometry": {"triangles": int(len(tris))}, "warnings": warn, "surface": None, "versions": {"su2": "v8", "service": "cfd-su2"}}
        import foam_post as FP
        out["surface"] = FP.encode_surface(surf)
        if keep_dir:
            out["_dir"] = work
        return out, tm
    finally:
        if not keep_dir:
            shutil.rmtree(work, ignore_errors=True)


def selftest():
    """Euler flow around a sphere (incompressible, 30 m/s): potential-flow theory gives Cp = 1 - 9/4 sin^2(theta): stagnation +1,
    equator -1.25, and no drag (d'Alembert). Accept Cp max 0.85-1.05 and Cp min -1.55 to -1.05. The drag of an Euler solution on a coarse tetrahedral mesh is numerical
    dissipation (reference: 0), so it is only bounded (|CD| < 0.15), not compared."""
    import struct
    t = time.time()
    phi = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0], [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi], [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1]], float)
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    tris = np.array([[v[a], v[b], v[c]] for a, b, c in f])
    for _ in range(3):
        out = []
        for a, b, c in tris:
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            out += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        tris = np.array(out)
    tris = tris / np.linalg.norm(tris, axis=2, keepdims=True) * 50.0                  # radius 50 mm
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    flip = (nrm * tris.mean(axis=1)).sum(axis=1) < 0
    tris[flip] = tris[flip][:, ::-1]
    buf = b"\0" * 80 + struct.pack("<I", len(tris)) + b"".join(struct.pack("<3f", 0, 0, 0) + t_.astype("<f4").tobytes() + b"\0\0" for t_ in tris)
    out, tm = run_su2(buf, {"velocity_ms": 30, "quality": "coarse", "physics": "euler", "max_iterations": 500, "units": "mm"}, budget_s=900)
    s_ = out["summary"]
    ok = 0.85 <= s_["cp_max"] <= 1.05 and -1.55 <= s_["cp_min"] <= -1.05 and abs(s_["Cd"]) < 0.15
    return {"ok": bool(ok), "case": "Euler sphere, potential-flow reference", "cp_max": round(s_["cp_max"], 3), "cp_max_expected": 1.0, "cp_min": round(s_["cp_min"], 3),
            "cp_min_expected": -1.25, "Cd": round(s_["Cd"], 4), "cells": out["mesh"]["cells"], "converged": s_["converged"], "seconds": round(time.time() - t, 1)}
