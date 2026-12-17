"""LOGE frame analysis: the skeleton IS a beam structure, so it can be analysed and sized directly (milliseconds, no meshing).

3-D Euler-Bernoulli frame elements (12 dof), round or hollow-round sections with the radius varying along each branch (each branch
segment is split into sub-elements with the local mean radius). Units: mm, N, MPa (N/mm2). Stress = axial + bending + torsion + shear,
von Mises at both element ends. `auto_size` is a fully-stressed design loop that scales branch radii to a target safety factor.
"""
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .skeleton import Skeleton, apply_ops

DEFAULT_SUBDIV = 4                      # elements per branch segment: sizing (auto_size) and verification (analyse) must use the same mesh


def _section(r, wall):
    ri = max(r - wall, 0.0) if wall else 0.0
    A = math.pi * (r * r - ri * ri)
    I = math.pi * (r ** 4 - ri ** 4) / 4.0
    return A, I, 2.0 * I


def _local_k(E, G, A, I, J, L):
    k = np.zeros((12, 12))
    a, t = E * A / L, G * J / L
    k[0, 0] = k[6, 6] = a; k[0, 6] = k[6, 0] = -a
    k[3, 3] = k[9, 9] = t; k[3, 9] = k[9, 3] = -t
    for (v, th, sgn) in ((1, 5, 1.0), (2, 4, -1.0)):                         # bending in the local xy plane (about z) and xz plane (about y)
        v2, th2 = v + 6, th + 6
        c = E * I / L ** 3
        k[v, v] = k[v2, v2] = 12 * c; k[v, v2] = k[v2, v] = -12 * c
        k[th, th] = k[th2, th2] = 4 * E * I / L; k[th, th2] = k[th2, th] = 2 * E * I / L
        k[v, th] = k[th, v] = sgn * 6 * E * I / L ** 2
        k[v, th2] = k[th2, v] = sgn * 6 * E * I / L ** 2
        k[v2, th] = k[th, v2] = -sgn * 6 * E * I / L ** 2
        k[v2, th2] = k[th2, v2] = -sgn * 6 * E * I / L ** 2
    return k


def _rotation(x):
    x = x / np.linalg.norm(x)
    ref = np.array([0, 0, 1.0]) if abs(x[2]) < 0.99 else np.array([0, 1.0, 0])
    y = np.cross(ref, x)
    y /= np.linalg.norm(y)
    return np.vstack([x, y, np.cross(x, y)])


def analyse(sk, material, loads, supports, subdiv=DEFAULT_SUBDIV, gravity=False):
    """material {E_mpa, nu, yield_mpa, density_g_cm3}; loads [{node, force [N], moment [N mm]}]; supports [node ids] (fixed) or [{node, dofs:[0..5]}]."""
    E, nu, sy = float(material["E_mpa"]), float(material.get("nu", 0.3)), float(material["yield_mpa"])
    G = E / (2 * (1 + nu))
    idx, pts = {}, []

    def node(key, p):
        if key not in idx:
            idx[key] = len(pts)
            pts.append(np.array(p, float))
        return idx[key]
    elems = []                                                              # (n0, n1, mean r, wall, branch, r at n0, r at n1)
    for bid in sk.branches:
        b = sk.branches[bid]
        prev = node(("n", b["a"]), sk.pos(b["a"]))
        w, count = sk.wall(bid), 0
        segs = sk.segments(bid)
        for si, (p0, p1, r0, r1) in enumerate(segs):
            for j in range(subdiv):
                f0, f1 = j / subdiv, (j + 1) / subdiv
                last = si == len(segs) - 1 and j == subdiv - 1
                q = p0 + (p1 - p0) * f1
                nx = node(("n", b["b"]), sk.pos(b["b"])) if last else node(("b", bid, count), q)
                count += 1
                rs, re = r0 + (r1 - r0) * f0, r0 + (r1 - r0) * f1
                elems.append((prev, nx, 0.5 * (rs + re), w, bid, rs, re))
                prev = nx
    n = len(pts)
    rows, cols, vals = [], [], []
    F = np.zeros(6 * n)
    store = []
    for (a, b_, r, w, bid, rs, re) in elems:
        d = pts[b_] - pts[a]
        L = float(np.linalg.norm(d))
        A, I, J = _section(r, w)
        kl = _local_k(E, G, A, I, J, L)
        R = _rotation(d)
        T = np.zeros((12, 12))
        for i in range(4):
            T[3 * i:3 * i + 3, 3 * i:3 * i + 3] = R
        kg = T.T @ kl @ T
        dofs = list(range(6 * a, 6 * a + 6)) + list(range(6 * b_, 6 * b_ + 6))
        for i in range(12):
            for j in range(12):
                rows.append(dofs[i]); cols.append(dofs[j]); vals.append(kg[i, j])
        store.append((a, b_, kl, T, A, I, J, r, L, bid, w, rs, re))
        if gravity and material.get("density_g_cm3"):
            wgt = material["density_g_cm3"] * 1e-9 * 9.81 * 1e3 * A * L / 2.0       # N per end node (g mm-3 -> kg mm-3 -> N)
            F[6 * a + 2] -= wgt; F[6 * b_ + 2] -= wgt
    K = coo_matrix((vals, (rows, cols)), shape=(6 * n, 6 * n)).tocsr()
    for ld in loads:
        i = idx[("n", ld["node"])]
        F[6 * i:6 * i + 3] += ld.get("force", [0, 0, 0])
        F[6 * i + 3:6 * i + 6] += ld.get("moment", [0, 0, 0])
    fixed = []
    for s in supports:
        nid, dof = (s, range(6)) if isinstance(s, str) else (s["node"], s.get("dofs", range(6)))
        i = idx[("n", nid)]
        fixed += [6 * i + int(d) for d in dof]
    free = np.array(sorted(set(range(6 * n)) - set(fixed)))
    if not len(free) or not fixed:
        raise ValueError("the structure needs at least one support and one free node")
    u = np.zeros(6 * n)
    u[free] = spsolve(K[free][:, free].tocsc(), F[free])
    react = (K @ u - F)[fixed]
    per = {}
    for (a, b_, kl, T, A, I, J, r, L, bid, w, rs, re) in store:
        ue = np.r_[u[6 * a:6 * a + 6], u[6 * b_:6 * b_ + 6]]
        f = kl @ (T @ ue)
        worst = 0.0
        for end, r_end in ((0, rs), (6, re)):
            # stiffness uses the element's mean section, but the STRESS is evaluated on the section that is actually at that end: with the
            # mean radius a tapered element under-estimated the stress at its thin end (SF 2.5 at 3 elements vs 2.2 at 16 on the same part)
            A_e, I_e, J_e = _section(r_end, w)
            N, Vy, Vz, Tq, My, Mz = f[end], f[end + 1], f[end + 2], f[end + 3], f[end + 4], f[end + 5]
            sig = abs(N) / A_e + math.hypot(My, Mz) * r_end / I_e
            tau = abs(Tq) * r_end / J_e + 4.0 / 3.0 * math.hypot(Vy, Vz) / A_e
            worst = max(worst, math.sqrt(sig * sig + 3 * tau * tau))
        per[bid] = max(per.get(bid, 0.0), worst)
    disp = np.array([np.linalg.norm(u[6 * i:6 * i + 3]) for i in range(n)])
    imax = int(disp.argmax())
    vm_max = max(per.values())
    crit = max(per, key=per.get)
    mass = material.get("density_g_cm3", 0) * 1e-3 * sum(_section(e[2], e[3])[0] * float(np.linalg.norm(pts[e[1]] - pts[e[0]])) for e in elems)
    return {"max_displacement_mm": float(disp[imax]), "max_displacement_at_mm": [round(float(v), 2) for v in pts[imax]], "max_von_mises_mpa": float(vm_max),
            "safety_factor": float(sy / vm_max) if vm_max > 0 else float("inf"), "critical_branch": crit,
            "branch_von_mises_mpa": {k: round(v, 3) for k, v in per.items()}, "branch_safety_factor": {k: round(sy / v, 3) if v > 0 else None for k, v in per.items()},
            "reactions_n": [round(float(v), 4) for v in react], "mass_g": round(float(mass), 4), "elements": len(store), "nodes": n}


def auto_size(sk, material, loads, supports, target_sf=2.0, iterations=15, min_r=0.5, max_r=60.0, lighten=True, subdiv=DEFAULT_SUBDIV, gravity=False):
    """Fully stressed design: scale each branch so its worst von Mises stress meets yield / target_sf. Returns (skeleton, history)."""
    cur, hist = sk.copy(), []
    for it in range(iterations):
        res = analyse(cur, material, loads, supports, subdiv, gravity)
        hist.append({"iteration": it, "safety_factor": round(res["safety_factor"], 3), "mass_g": res["mass_g"], "max_von_mises_mpa": round(res["max_von_mises_mpa"], 2)})
        ops, worst = [], 0.0
        for bid, vm in res["branch_von_mises_mpa"].items():
            sf = material["yield_mpa"] / vm if vm > 0 else 1e9
            f = (target_sf / sf) ** (1.0 / 3.0)                          # bending dominated: stress ~ 1/r^3
            if sf < target_sf or (lighten and sf > 1.25 * target_sf):
                f = min(max(f, 0.8), 1.5)
                ra, rb = cur.radii(bid)
                if f * min(ra, rb) < min_r:
                    f = min_r / min(ra, rb)
                if f * max(ra, rb) > max_r:
                    f = max_r / max(ra, rb)
                if abs(f - 1) > 0.02:
                    ops.append({"op": "scale_radius", "branch": bid, "factor": f})
            worst = max(worst, abs(f - 1))
        if not ops:
            break
        cur, _, _, _ = apply_ops(cur, ops)
    final = analyse(cur, material, loads, supports, subdiv, gravity)
    hist.append({"iteration": len(hist), "safety_factor": round(final["safety_factor"], 3), "mass_g": final["mass_g"], "max_von_mises_mpa": round(final["max_von_mises_mpa"], 2)})
    return cur, hist, final
