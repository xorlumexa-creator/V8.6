"""Code_Aster back end of the Lumexa solver service (replaces CalculiX).

The service keeps doing what it did: gmsh imports the STEP, builds the 10-node tet mesh, matches faces and turns every
load into nodal forces.  This module takes that finished model (nodes, tet10 cells, fixed nodes, nodal forces, material,
thermal data), writes it as a native Code_Aster mesh (.mail) plus a .comm command file, runs `run_aster` and returns the
same nodal dictionaries the CalculiX reader used to return, so everything after the solve is unchanged.

Analyses (all linear, units mm - N - MPa, temperature in degC, heat in mW):
  static    MECA_STATIQUE, MUMPS
  buckling  linear buckling: static solve with the ACTUAL load -> geometric stiffness -> CALC_MODES (MODE_FLAMB); the
            eigenvalues are the factors the load must be multiplied by to buckle the part
  thermal   steady heat conduction (THER_LINEAIRE) -> temperature field -> thermo-elastic stress (AFFE_VARC) + any forces

Only numpy is needed in the service process; Code_Aster runs in its own python (conda-forge package `code-aster`),
found through ASTER_BIN (path of run_aster), else PATH, else $ASTER_PREFIX/bin, else the conda env named in ASTER_ENV."""
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

ASTER_THREADS = max(1, int(os.environ.get("ASTER_THREADS", os.environ.get("CCX_THREADS", "1") if os.environ.get("CCX_ALLOW_MULTITHREAD") else
                                          str(min(4, os.cpu_count() or 1)))))
ASTER_MEMORY_MB = int(os.environ.get("ASTER_MEMORY_MB", "3000"))
ASTER_LINEAR_SOLVER = os.environ.get("ASTER_LINEAR_SOLVER", "MUMPS").upper()        # MUMPS | MULT_FRONT | LDLT
_NAME_LIMIT = 8                                                                      # the .mail format allows 8 characters per name


class AsterError(Exception):
    def __init__(self, stage, msg):
        super().__init__(msg)
        self.stage = stage


# ---------------------------------------------------------------------------------------------- discovery
def find_aster():
    """Path of the run_aster launcher, or None."""
    cands = [os.environ.get("ASTER_BIN", "").strip()]
    cands.append(shutil.which("run_aster") or "")
    cands.append(os.path.join(os.path.dirname(sys.executable), "run_aster"))         # the service runs inside the conda env that holds Code_Aster
    for key in ("ASTER_PREFIX", "CONDA_PREFIX"):
        if os.environ.get(key):
            cands.append(os.path.join(os.environ[key], "bin", "run_aster"))
    if os.environ.get("ASTER_ENV"):
        cands.append(os.path.join(os.environ["ASTER_ENV"], "bin", "run_aster"))
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


_VERSION = {}


def version():
    b = find_aster()
    if not b:
        return "unavailable (run_aster not found: set ASTER_BIN)"
    if b not in _VERSION:
        try:
            r = subprocess.run([b, "--version"], capture_output=True, text=True, timeout=30)
            _VERSION[b] = (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "unknown"
        except Exception as e:
            return f"unavailable ({type(e).__name__})"
    return _VERSION[b]


# ---------------------------------------------------------------------------------------------- mesh
def tet10_gmsh_to_aster(conn):
    """gmsh 10-node tet order -> Code_Aster TETRA10: corners 1-4, then mid-edges 1-2, 2-3, 3-1, 1-4, 2-4, 3-4.
    gmsh lists 1-2, 2-3, 3-1, 1-4, 3-4, 2-4, so the last two swap."""
    return np.asarray(conn)[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]


def _wrap(tokens, width=76):
    line, out = [], []
    n = 0
    for t in tokens:
        if n + len(t) + 1 > width and line:
            out.append(" ".join(line))
            line, n = [], 0
        line.append(t)
        n += len(t) + 1
    if line:
        out.append(" ".join(line))
    return out


def write_mail(path, node_ids, coords, conn_gmsh, node_groups, tri_groups=None):
    """Native Code_Aster mesh. node_ids/coords: the nodes USED by the cells (any order); conn_gmsh: (ncell, 10) gmsh node ids.
    node_groups: {name: iterable of node ids};  tri_groups: {name: (n, 6) array of tri6 gmsh node ids}.
    Returns the node-id array in file order (position i  <->  node "N{i+1}")."""
    ids = np.asarray(node_ids, int)
    pos = {int(n): i for i, n in enumerate(ids)}
    nm = lambda n: f"N{pos[int(n)] + 1}"
    lines = ["TITRE", "lumexa", "FINSF", "COOR_3D"]
    lines += [f"N{i + 1} {c[0]:.12g} {c[1]:.12g} {c[2]:.12g}" for i, c in enumerate(np.asarray(coords, float))]
    lines += ["FINSF", "TETRA10"]
    for i, c in enumerate(tet10_gmsh_to_aster(conn_gmsh)):
        lines += _wrap([f"M{i + 1}"] + [nm(n) for n in c])
    lines.append("FINSF")
    nc = len(conn_gmsh)
    nt = 0
    tri_names = {}
    if tri_groups:
        lines.append("TRIA6")
        for g, tri in tri_groups.items():
            names = []
            for row in np.asarray(tri, int).reshape(-1, 6):
                nt += 1
                names.append(f"S{nt}")
                lines += _wrap([f"S{nt}"] + [nm(n) for n in row])
            tri_names[g] = names
        lines.append("FINSF")
    lines += ["GROUP_MA NOM=VOL"] + _wrap([f"M{i + 1}" for i in range(nc)]) + ["FINSF"]
    for g, names in tri_names.items():
        lines += [f"GROUP_MA NOM={g}"] + _wrap(names) + ["FINSF"]
    for g, nodes in node_groups.items():
        if len(g) > _NAME_LIMIT:
            raise ValueError(f"group name {g!r} longer than {_NAME_LIMIT} characters")
        lines += [f"GROUP_NO NOM={g}"] + _wrap([nm(n) for n in sorted(int(v) for v in nodes)]) + ["FINSF"]
    lines.append("FIN")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return ids


# ---------------------------------------------------------------------------------------------- command file
_COMM = r'''
import json, time
import numpy as np
J = json.load(open(@JOB@))
T0 = time.time()
DEBUT(LANG="EN")
mesh = LIRE_MAILLAGE(FORMAT="ASTER", UNITE=20)
SOLV = _F(METHODE=J["linear_solver"])
alpha = J.get("alpha", 0.0)
mat = DEFI_MATERIAU(ELAS=_F(E=J["E"], NU=J["nu"], ALPHA=alpha) if J["analysis"] == "thermal" else _F(E=J["E"], NU=J["nu"]))
out = {}

def nodal(field, ncmp):
    sf = field.toSimpleFieldOnNodes()
    vals, mask = sf.getValues()
    return np.asarray(vals, float).reshape(-1, ncmp), np.asarray(mask, bool).reshape(-1, ncmp)

affe_varc = None
if J["analysis"] == "thermal":
    th = J["thermal"]
    modth = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(GROUP_MA=tuple(["VOL"] + th["flux_groups"]), PHENOMENE="THERMIQUE", MODELISATION="3D"))
    mth = DEFI_MATERIAU(THER=_F(LAMBDA=th["k"], RHO_CP=1.0))
    chmth = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(GROUP_MA="VOL", MATER=mth))
    kw = dict(MODELE=modth, TEMP_IMPO=[_F(GROUP_NO=g, TEMP=v) for g, v in th["temp_groups"]])
    if th["flux_groups"]:
        kw["FLUX_REP"] = [_F(GROUP_MA=g, FLUN=q) for g, q in zip(th["flux_groups"], th["flux_values"])]
    chth = AFFE_CHAR_THER(**kw)
    tres = THER_LINEAIRE(MODELE=modth, CHAM_MATER=chmth, EXCIT=_F(CHARGE=chth), SOLVEUR=SOLV, TYPE_CALCUL="STAT",
                         INCREMENT=_F(LIST_INST=DEFI_LIST_REEL(VALE=0.0)))
    tfield = CREA_CHAMP(TYPE_CHAM="NOEU_TEMP_R", OPERATION="EXTR", RESULTAT=tres, NOM_CHAM="TEMP", INST=0.0)
    tv, tm = nodal(tfield, 1)
    out["temp"] = tv[:, 0]
    affe_varc = _F(GROUP_MA="VOL", NOM_VARC="TEMP", CHAM_GD=tfield, VALE_REF=th["t_ref"])

model = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(GROUP_MA="VOL", PHENOMENE="MECANIQUE", MODELISATION="3D"))
if affe_varc is not None:
    chmat = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(GROUP_MA="VOL", MATER=mat), AFFE_VARC=affe_varc)
else:
    chmat = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(GROUP_MA="VOL", MATER=mat))
lkw = dict(MODELE=model, DDL_IMPO=_F(GROUP_NO="FIX", DX=0.0, DY=0.0, DZ=0.0))
if J["forces"]:
    lkw["FORCE_NODALE"] = [_F(NOEUD=f[0], FX=f[1], FY=f[2], FZ=f[3]) for f in J["forces"]]
load = AFFE_CHAR_MECA(**lkw)
out["t_setup"] = time.time() - T0

resu = MECA_STATIQUE(MODELE=model, CHAM_MATER=chmat, EXCIT=_F(CHARGE=load), SOLVEUR=SOLV)
cc = dict(CONTRAINTE=("SIGM_NOEU",), FORCE=("REAC_NODA",))
if J["analysis"] == "buckling":
    cc["CONTRAINTE"] = ("SIGM_NOEU", "SIEF_ELGA")
resu = CALC_CHAMP(reuse=resu, RESULTAT=resu, **cc)
dv, dm = nodal(resu.getField("DEPL", 1), 3)
sv, sm = nodal(resu.getField("SIGM_NOEU", 1), 6)
rv, rm = nodal(resu.getField("REAC_NODA", 1), 3)
out.update(disp=dv, sig=sv, reac=rv, xyz=np.asarray(mesh.getCoordinates().getValues(), float).reshape(-1, 3),
           have=(dm.all(axis=1) & sm.all(axis=1)))
out["t_static"] = time.time() - T0

if J["analysis"] == "buckling":
    rigi = CALC_MATR_ELEM(OPTION="RIGI_MECA", MODELE=model, CHAM_MATER=chmat, CHARGE=load)
    num = NUME_DDL(MATR_RIGI=rigi)
    K = ASSE_MATRICE(MATR_ELEM=rigi, NUME_DDL=num)
    sief = resu.getField("SIEF_ELGA", 1)
    rigg = CALC_MATR_ELEM(OPTION="RIGI_GEOM", MODELE=model, SIEF_ELGA=sief)
    KG = ASSE_MATRICE(MATR_ELEM=rigg, NUME_DDL=num)
    nm = int(J["buckle_modes"])
    modes = CALC_MODES(MATR_RIGI=K, MATR_RIGI_GEOM=KG, TYPE_RESU="MODE_FLAMB", OPTION="PLUS_PETITE",
                       CALC_CHAR_CRIT=_F(NMAX_CHAR_CRIT=nm), SOLVEUR=SOLV, VERI_MODE=_F(STOP_ERREUR="NON"))
    ranks = list(modes.getAccessParameters()["NUME_ORDRE"])
    out["buck_factors"] = np.asarray(modes.getParameters()["CHAR_CRIT"], float)
    out["buck_ranks"] = np.asarray(ranks, int)
    shapes = []
    for rk in ranks:
        sv_, sm_ = nodal(modes.getField("DEPL", rk), 3)
        shapes.append(sv_)
    out["buck_shapes"] = np.asarray(shapes, float)
out["t_total"] = time.time() - T0
np.savez(J["out"], **out)
FIN()
'''

_EXPORT = """P actions make_etude
P ncpus {threads}
P memory_limit {mem}
P time_limit {tl}
F comm {comm} D 1
F mail {mail} D 20
F mess {mess} R 6
"""


def _mess_errors(text):
    """Text of the first fatal / exception block of a Code_Aster .mess file, as one short string."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if re.search(r"║\s*<(F|S|EXCEPTION|E)>", ln):
            body = []
            for nxt in lines[i:i + 40]:
                if nxt.strip().startswith("╚"):
                    break
                t = re.sub(r"[║╔╗╚╝=]", " ", nxt).strip()
                if t:
                    body.append(t)
            return " ".join(body)[:700]
    py = [l for l in lines if "Traceback" in l or l.startswith(("NameError", "TypeError", "ValueError", "KeyError", "AttributeError"))]
    return (py[0] if py else "")[:300]


def run_job(workdir, job, timeout_s):
    """Run one analysis. job: dict (see _COMM) and the mesh already written to workdir/job.mail. Returns the npz contents as a dict."""
    exe = find_aster()
    if not exe:
        raise AsterError("setup", "Code_Aster (run_aster) not found on this machine: set ASTER_BIN or install conda-forge `code-aster`")
    out_path = os.path.join(workdir, "aster_out.npz")
    job = dict(job, out=out_path, linear_solver=ASTER_LINEAR_SOLVER)
    jpath = os.path.join(workdir, "job.json")
    with open(jpath, "w") as fh:
        json.dump(job, fh)
    comm = os.path.join(workdir, "job.comm")
    with open(comm, "w") as fh:
        fh.write(_COMM.replace("@JOB@", repr(jpath)))
    export = os.path.join(workdir, "job.export")
    mess = os.path.join(workdir, "job.mess")
    with open(export, "w") as fh:
        fh.write(_EXPORT.format(threads=ASTER_THREADS, mem=ASTER_MEMORY_MB, tl=max(60, int(timeout_s)), comm=comm,
                                mail=os.path.join(workdir, "job.mail"), mess=mess))
    env = dict(os.environ, OMP_NUM_THREADS=str(ASTER_THREADS), OPENBLAS_NUM_THREADS=str(ASTER_THREADS), MKL_NUM_THREADS=str(ASTER_THREADS))
    t0 = time.time()
    try:
        r = subprocess.run([exe, export], cwd=workdir, capture_output=True, text=True, env=env, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        raise AsterError("solve", f"Code_Aster exceeded {timeout_s:.0f}s")
    text = open(mess, errors="ignore").read() if os.path.exists(mess) else ""
    if r.returncode != 0 or not os.path.exists(out_path):
        msg = _mess_errors(text) or " | ".join((r.stdout + r.stderr).strip().splitlines()[-4:])
        raise AsterError("solve", f"Code_Aster failed (exit {r.returncode}): {msg[:700]}")
    with np.load(out_path) as z:
        res = {k: z[k] for k in z.files}
    res["wall_s"] = time.time() - t0
    res["alarms"] = len(re.findall(r"║ <A>", text))
    return res


# ---------------------------------------------------------------------------------------------- one model, one run
# Code_Aster stores a symmetric tensor as XX YY ZZ XY XZ YZ; the service (and CalculiX before it) uses XX YY ZZ XY YZ ZX.
_ASTER_TO_SERVICE_6 = [0, 1, 2, 3, 5, 4]


def solve_model(workdir, node_xyz, conn, fixed_nodes, forces, E_mpa, nu, analysis="static", thermal=None, buckle_modes=3, timeout_s=840.0):
    """node_xyz {gmsh id: xyz mm}; conn (ncell, 10) gmsh tet10 ids; fixed_nodes: ids clamped in x, y, z; forces {id: (fx, fy, fz)} N.
    thermal (analysis == 'thermal'): {"k_w_mk", "alpha_per_c", "t_ref_c", "temps": {id: degC}, "flux_faces": [(tri6 gmsh ids (n,6), power_mw)]}.
    Returns {"DISP": {id: (ux, uy, uz)}, "STRESS": {id: 6-tuple (XX YY ZZ XY YZ ZX)}, "NDTEMP": {id: (T,)}, "FORC": {fixed id: (rx, ry, rz)},
    "reaction_total": (rx, ry, rz), "buckling": {...} or None, "timing": {...}, "alarms": n}."""
    if analysis not in ("static", "buckling", "thermal"):
        raise AsterError("setup", f"unknown analysis {analysis!r}")
    conn = np.asarray(conn, int)
    used = np.unique(conn)
    ids = np.array([int(n) for n in used])
    coords = np.array([node_xyz[int(n)] for n in ids], float)
    fixed = sorted(int(n) for n in fixed_nodes if int(n) in set(used.tolist()))
    if not fixed:
        raise AsterError("setup", "no fixed node belongs to the mesh: the stiffness matrix would be singular")
    node_groups = {"FIX": fixed}
    tri_groups = {}
    job = {"analysis": analysis, "E": float(E_mpa), "nu": float(nu), "buckle_modes": 2 * int(buckle_modes) + 2}   # both load signs come back
    pos = {int(n): i for i, n in enumerate(ids)}
    nm = lambda n: f"N{pos[int(n)] + 1}"
    uset = set(ids.tolist())
    job["forces"] = [[nm(n), float(f[0]), float(f[1]), float(f[2])] for n, f in sorted(forces.items())
                     if int(n) in uset and (f[0] or f[1] or f[2])]
    if analysis == "buckling" and not job["forces"]:
        raise AsterError("setup", "a buckling analysis needs a load")
    if analysis == "thermal":
        if not thermal:
            raise AsterError("setup", "a thermal analysis needs the thermal data")
        by_val = {}
        for n, t in (thermal.get("temps") or {}).items():
            if int(n) in uset:
                by_val.setdefault(round(float(t), 9), []).append(int(n))
        if not by_val:
            raise AsterError("setup", "a thermal case needs at least one temperature node")
        temp_groups = []
        for i, (v, nodes) in enumerate(sorted(by_val.items())):
            node_groups[f"T{i}"] = nodes
            temp_groups.append([f"T{i}", v])
        flux_groups, flux_values = [], []
        for i, (tri, p_mw) in enumerate(thermal.get("flux_faces") or []):
            tri = np.asarray(tri, int).reshape(-1, 6)
            p0, p1, p2 = (np.array([node_xyz[int(n)] for n in tri[:, k]], float) for k in range(3))
            area = float(0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1).sum())
            if area <= 0:
                raise AsterError("setup", "a heat-input face has zero area")
            tri_groups[f"F{i}"] = tri
            flux_groups.append(f"F{i}")
            flux_values.append(float(p_mw) / area)             # FLUN > 0 is heat flowing INTO the body (checked: bar with a flux end, T = P L / k A)
        job["alpha"] = float(thermal["alpha_per_c"])
        job["thermal"] = {"k": float(thermal["k_w_mk"]), "t_ref": float(thermal["t_ref_c"]), "temp_groups": temp_groups,
                          "flux_groups": flux_groups, "flux_values": flux_values}
    write_mail(os.path.join(workdir, "job.mail"), ids, coords, conn, node_groups, tri_groups)
    res = run_job(workdir, job, timeout_s)
    xyz = res["xyz"]
    if xyz.shape != coords.shape or float(np.abs(xyz - coords).max()) > 1e-6 * max(1.0, float(np.abs(coords).max())):
        raise AsterError("results", "Code_Aster returned its nodes in a different order than they were written: results cannot be mapped")
    have = res["have"]
    disp = {int(n): tuple(map(float, res["disp"][i])) for i, n in enumerate(ids) if have[i]}
    stress = {int(n): tuple(map(float, res["sig"][i][_ASTER_TO_SERVICE_6])) for i, n in enumerate(ids) if have[i]}
    out = {"DISP": disp, "STRESS": stress, "NDTEMP": {}, "FORC": {}, "alarms": int(res["alarms"]),
           "timing": {k: round(float(res[k]), 2) for k in ("t_setup", "t_static", "t_total", "wall_s") if k in res}}
    if "temp" in res:
        out["NDTEMP"] = {int(n): (float(res["temp"][i]),) for i, n in enumerate(ids)}
    rf = res["reac"][[pos[n] for n in fixed]]
    out["FORC"] = {n: tuple(map(float, rf[i])) for i, n in enumerate(fixed)}
    out["reaction_total"] = tuple(float(v) for v in rf.sum(axis=0))
    out["buckling"] = None
    if analysis == "buckling":
        facs = [float(v) for v in res["buck_factors"]]
        out["buckling"] = {"factors": facs, "shapes": res["buck_shapes"], "ids": ids}
    return out
