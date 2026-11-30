"""Reads an OpenFOAM case (ASCII) and turns it into engineering numbers. No OpenFOAM binary needed.

Why this does not use function objects: some packaged builds crash on any function object, and the same code then
behaves identically on every OpenFOAM version. For each wall face of the part we take

  pressure   p_face = p of the owner cell      (zeroGradient, exactly what OpenFOAM's `forces` does)
  wall shear tau    = rho * (nu + nut_wall) * U_t / y     (U_t: tangential velocity of the wall cell, y: wall distance)
             which is how OpenFOAM evaluates wallShearStress with a wall function.

and sum  F = sum( p * Sf + tau * |Sf| )  with Sf the face area vector pointing out of the fluid (= into the part).
"""
import base64
import os
import re

import numpy as np


# ------------------------------------------------------------------------------------------------ low level readers
def _lines(path):
    with open(path, "r", errors="ignore") as fh:
        return fh.read().split("\n")


def _list_span(lines, start=0):
    """Index range [a, b) of the entries of the first `N ( ... )` list at/after `start` (one entry per line)."""
    i = start
    while i < len(lines) and not re.fullmatch(r"\s*\d+\s*", lines[i]):
        i += 1
    n = int(lines[i])
    j = i + 1
    while lines[j].strip() != "(":
        j += 1
    return j + 1, j + 1 + n, n


def read_labels(path):
    ls = _lines(path)
    a, b, n = _list_span(ls)
    return np.array(ls[a:b], dtype=np.int64)


def read_points(path):
    ls = _lines(path)
    a, b, n = _list_span(ls)
    return np.fromstring(" ".join(ls[a:b]).replace("(", " ").replace(")", " "), sep=" ").reshape(n, 3)


def read_boundary(case):
    """{patch: {'type','nFaces','startFace'}}"""
    txt = open(os.path.join(case, "constant/polyMesh/boundary"), errors="ignore").read()
    out = {}
    for m in re.finditer(r"\n\s*(\w+)\s*\n\s*\{([^{}]*)\}", txt):
        body = m.group(2)
        nf, sf, ty = re.search(r"nFaces\s+(\d+)", body), re.search(r"startFace\s+(\d+)", body), re.search(r"type\s+(\w+)", body)
        if nf and sf:
            out[m.group(1)] = {"type": ty.group(1) if ty else "", "nFaces": int(nf.group(1)), "startFace": int(sf.group(1))}
    return out


def _face_vertex_lists(case, ids):
    """Vertex-id arrays for the requested face ids (faceList written as `4(a b c d)` per line, or compact)."""
    path = os.path.join(case, "constant/polyMesh/faces")
    ls = _lines(path)
    head = "\n".join(ls[:20])
    out = {}
    if "faceCompactList" in head:
        a, b, n = _list_span(ls)                            # offsets
        offs = np.array(ls[a:b], dtype=np.int64)
        c, d, m = _list_span(ls, b)                         # flat labels
        flat = np.array(ls[c:d], dtype=np.int64)
        for i in ids:
            out[int(i)] = flat[offs[i]:offs[i + 1]]
        return out
    a, b, n = _list_span(ls)
    for i in ids:
        s = ls[a + int(i)]
        out[int(i)] = np.array(s[s.index("(") + 1:s.rindex(")")].split(), dtype=np.int64)
    return out


def _face_geometry(points, vlists):
    """{id: (centre, area_vector)} with a fan around the vertex average."""
    res = {}
    for i, v in vlists.items():
        p = points[v]
        c = p.mean(axis=0)
        sf = np.zeros(3)
        for k in range(len(v)):
            sf += 0.5 * np.cross(p[k] - c, p[(k + 1) % len(v)] - c)
        res[i] = (c, sf)
    return res


def _parse_list(txt, ncomp):
    m = re.search(r"nonuniform\s+List<\w+>\s*(\d+)\s*\(", txt)
    if m:
        n = int(m.group(1))
        body = txt[m.end():]
        end = body.rfind(")") if ncomp == 1 else None
        arr = np.fromstring(body.replace("(", " ").replace(")", " ") if ncomp > 1 else body[:end], sep=" ", count=n * ncomp)
        return arr.reshape(n, ncomp) if ncomp > 1 else arr
    m = re.search(r"uniform\s+(\(?[^;]+\)?)\s*;", txt)
    if m:
        return np.fromstring(m.group(1).replace("(", " ").replace(")", " "), sep=" ")
    return None


def read_internal(path, ncomp):
    txt = open(path, errors="ignore").read()
    m = re.search(r"internalField\s+(.*?);\s*\n\s*boundaryField", txt, re.S)
    if not m:
        raise ValueError(f"no internalField in {path}")
    body = m.group(1)
    if body.lstrip().startswith("uniform"):
        return np.fromstring(body.replace("uniform", "").replace("(", " ").replace(")", " "), sep=" ")
    # nonuniform: take the list up to the last ')' of this block only
    nm = re.search(r"nonuniform\s+List<\w+>\s*(\d+)\s*\(", body)
    n = int(nm.group(1))
    inner = body[nm.end():]
    inner = inner[:inner.rfind(")")]
    arr = np.fromstring(inner.replace("(", " ").replace(")", " "), sep=" ", count=n * ncomp)
    return arr.reshape(n, ncomp) if ncomp > 1 else arr


def read_patch_values(path, patch, ncomp, n_faces):
    """Per-face boundary values of `patch`, or None when the file has none (e.g. zeroGradient / noSlip)."""
    if not os.path.exists(path):
        return None
    txt = open(path, errors="ignore").read()
    bf = txt[txt.index("boundaryField"):]
    m = re.search(r"\n\s*%s\s*\n\s*\{(.*?)\n\s*\}" % re.escape(patch), bf, re.S)
    if not m:
        return None
    v = re.search(r"\bvalue\s+(.*)", m.group(1), re.S)
    if not v:
        return None
    arr = _parse_list(v.group(1), ncomp)
    if arr is None:
        return None
    if arr.ndim == 1 and ncomp == 1 and arr.size == 1:
        return np.full(n_faces, float(arr[0]))
    return arr if len(arr) == n_faces else None


def latest_time(case):
    ts = []
    for d in os.listdir(case):
        try:
            ts.append((float(d), d))
        except ValueError:
            pass
    ts = [t for t in ts if t[0] > 0] or ts
    return max(ts)[1] if ts else None


# ------------------------------------------------------------------------------------------------ solver log
def parse_log(text):
    iters = [int(x) for x in re.findall(r"^Time = (\d+)\s*$", text, re.M)]
    last = {}
    for fld, val in re.findall(r"Solving for (\w+), Initial residual = ([-+0-9.eE]+)", text):
        last[fld] = float(val)
    converged = bool(re.search(r"SIMPLE solution converged in (\d+) iterations", text))
    m = re.search(r"SIMPLE solution converged in (\d+) iterations", text)
    first = {}
    for fld, val in re.findall(r"Solving for (\w+), Initial residual = ([-+0-9.eE]+)", text):
        first.setdefault(fld, float(val))
    return {"iterations": (int(m.group(1)) if m else (iters[-1] if iters else 0)), "converged": converged,
            "final_residuals": last, "first_residuals": first,
            "diverged": bool(re.search(r"sigFpe|Foam::error::printStack|FOAM FATAL|\bnan\b", text)) or any(v != v or v > 1e6 for v in last.values())}


# ------------------------------------------------------------------------------------------------ the engineering numbers
def wall_loads(case, info, patch="part", time_name=None):
    """info comes from foam_case.build_case (rho, nu, flow_dir, centre_m, A_ref_m2, U, L_ref_m, scale_to_m).
    Returns (summary dict, surface array (n, 8): centre_xyz_mm, area_mm2, traction_xyz_MPa (force on the part per area), p_pa)."""
    t = time_name or latest_time(case)
    if t in (None, "0"):
        raise ValueError("the solver wrote no result time directory")
    rho, nu = info["rho"], info["nu"]
    bnd = read_boundary(case)
    if patch not in bnd:
        raise ValueError(f"patch '{patch}' not in the mesh (patches: {sorted(bnd)}): snappyHexMesh did not create the wall")
    sf0, nf = bnd[patch]["startFace"], bnd[patch]["nFaces"]
    owner = read_labels(os.path.join(case, "constant/polyMesh/owner"))
    neigh = read_labels(os.path.join(case, "constant/polyMesh/neighbour"))
    points = read_points(os.path.join(case, "constant/polyMesh/points"))
    p_c = read_internal(os.path.join(case, t, "p"), 1)
    U_c = read_internal(os.path.join(case, t, "U"), 3)
    wall_faces = np.arange(sf0, sf0 + nf)
    cells = owner[wall_faces]

    # cell centres of the wall cells = mean of their face centres
    nbr_full = np.concatenate([neigh, -np.ones(len(owner) - len(neigh), dtype=np.int64)])
    cset = np.unique(cells)
    mask = np.isin(owner, cset) | np.isin(nbr_full, cset)
    face_ids = np.nonzero(mask)[0]
    geo = _face_geometry(points, _face_vertex_lists(case, set(face_ids.tolist()) | set(wall_faces.tolist())))
    cset_s = set(int(c) for c in cset)
    acc, cnt = {}, {}
    for f in face_ids:
        c_geo = geo[int(f)][0]
        for cell in (int(owner[f]), int(nbr_full[f])):
            if cell in cset_s:
                acc[cell] = acc.get(cell, 0) + c_geo
                cnt[cell] = cnt.get(cell, 0) + 1
    cc = {c: acc[c] / cnt[c] for c in acc}

    nut_w = read_patch_values(os.path.join(case, t, "nut"), patch, 1, nf)
    if nut_w is None:
        nut_w = np.zeros(nf)
    centres, Sf, p_kin, F_v, ys = np.zeros((nf, 3)), np.zeros((nf, 3)), np.zeros(nf), np.zeros((nf, 3)), np.zeros(nf)
    for i, f in enumerate(wall_faces):
        fc, sv = geo[int(f)]
        a = np.linalg.norm(sv)
        n_hat = sv / a                                        # out of the fluid, i.e. into the part
        cell = int(cells[i])
        y = max(float((fc - cc[cell]) @ n_hat), 1e-12)
        uc = U_c[cell]
        ut = uc - (uc @ n_hat) * n_hat
        tau = rho * (nu + nut_w[i]) * ut / y                  # Pa, acts on the part along the fluid motion
        centres[i], Sf[i], p_kin[i], ys[i] = fc, sv, p_c[cell], y
        F_v[i] = tau * a
    area = np.linalg.norm(Sf, axis=1)
    F_p = (rho * p_kin)[:, None] * Sf
    F_tot = F_p + F_v
    cofr = np.asarray(info["centre_m"], float)
    mom = lambda F: np.cross(centres - cofr, F).sum(axis=0)
    fd = np.asarray(info["flow_dir"], float)
    q, aref, L = info["q_dyn_pa"], info["A_ref_m2"], info["L_ref_m"]
    Fp, Fv, Ft = F_p.sum(axis=0), F_v.sum(axis=0), F_tot.sum(axis=0)
    drag = float(Ft @ fd)
    side = np.cross(fd, [0, 0, 1.0]) if abs(fd[2]) < 0.9 else np.cross(fd, [0, 1.0, 0])
    side /= np.linalg.norm(side)
    lift_dir = np.cross(side, fd)                             # right-handed: drag x lift = side
    summary = {
        "time": t, "wall_faces": int(nf),
        "force_total_n": [float(v) for v in Ft], "force_pressure_n": [float(v) for v in Fp], "force_viscous_n": [float(v) for v in Fv],
        "drag_n": drag, "drag_pressure_n": float(Fp @ fd), "drag_viscous_n": float(Fv @ fd),
        "lift_n": float(Ft @ lift_dir), "side_n": float(Ft @ side), "lift_dir": [float(v) for v in lift_dir],
        "moment_total_nm": [float(v) for v in mom(F_tot)], "moment_about_m": [float(v) for v in cofr],
        "Cd": drag / (q * aref) if q * aref > 0 else None, "Cl": float(Ft @ lift_dir) / (q * aref) if q * aref > 0 else None,
        "q_dyn_pa": q, "A_ref_m2": aref,
        "p_max_pa": float(rho * p_kin.max()), "p_min_pa": float(rho * p_kin.min()),
        "cp_max": float(rho * p_kin.max() / q), "cp_min": float(rho * p_kin.min() / q),
        "wall_area_m2": float(area.sum()),
        "y_plus": _yplus_stats(rho, nu, nut_w, F_v, area, ys),
    }
    p_max_i = int(np.argmax(p_kin))
    summary["p_max_at_mm"] = [float(v * 1000.0) for v in centres[p_max_i]]
    k = 1.0 / info["scale_to_m"] if info.get("scale_to_m") else 1000.0          # metres -> file units (mm)
    n_hat_all = Sf / np.maximum(area[:, None], 1e-30)
    trac_pa = (rho * p_kin)[:, None] * n_hat_all + np.where(area[:, None] > 0, F_v / np.maximum(area[:, None], 1e-30), 0)
    shear_flow = (np.where(area[:, None] > 0, F_v / np.maximum(area[:, None], 1e-30), 0.0) @ fd)[:, None]     # Pa along the flow; < 0 = reversed
    surf = np.hstack([centres * k, (area * k * k)[:, None], trac_pa * 1e-6, (rho * p_kin)[:, None], shear_flow]).astype(np.float32)
    return summary, surf


def _yplus_stats(rho, nu, nut_w, F_v, area, y):
    tau = np.linalg.norm(F_v, axis=1) / np.maximum(area, 1e-30) / rho            # kinematic wall shear
    u_tau = np.sqrt(np.maximum(tau, 0))
    yp = u_tau * y / nu
    if not len(yp):
        return None
    return {"min": float(yp.min()), "mean": float(yp.mean()), "max": float(yp.max()),
            "fraction_30_300": float(np.mean((yp >= 30) & (yp <= 300)))}


def encode_surface(surf: np.ndarray) -> dict:
    """Compact transport format: float32, columns [cx, cy, cz (mm), area (mm2), tx, ty, tz (MPa: force on the part per
    area, pressure + shear), p (Pa), shear along the flow (Pa)]."""
    return {"columns": ["cx_mm", "cy_mm", "cz_mm", "area_mm2", "tx_mpa", "ty_mpa", "tz_mpa", "p_pa", "shear_flow_pa"],
            "n": int(len(surf)), "dtype": "float32", "data_b64": base64.b64encode(surf.astype("<f4").tobytes()).decode()}


def decode_surface(payload: dict) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(payload["data_b64"]), dtype="<f4")
    return raw.reshape(payload["n"], len(payload["columns"])).astype(float)
