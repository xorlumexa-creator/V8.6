"""Failure zones on the part surface, from each solver, and the coupling between them.

structural zones : connected groups of surface nodes where the von Mises stress reaches the allowable (yield / required SF)
fluid zones      : stagnation (high pressure), suction (low pressure) and separated flow (reversed wall shear)
coupled zones    : for every structural zone, which fluid zone sits on / next to it, how much force the fluid applies there,
                   and so whether the failure is flow-driven (fix the shape) or not (fix the structure: root, hole, support)

Pure numpy/scipy; works on the arrays the services already return.
"""
import numpy as np

try:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
except Exception:                                            # pragma: no cover
    cKDTree = None


PREFIX = {"structural": "S", "stagnation": "P", "suction": "U", "separated": "R"}     # P pressure, U under-pressure, R reversed flow


def _components(points, link):
    n = len(points)
    if n == 0:
        return np.zeros(0, int), 0
    if cKDTree is None:
        return np.zeros(n, int), 1
    pairs = np.array(list(cKDTree(points).query_pairs(link)), dtype=int).reshape(-1, 2)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    n_comp, lab = connected_components(g, directed=False)
    return lab, int(n_comp)


def find_zones(points, values, mask, link_mm, areas=None, min_points=3, top=6, kind="zone"):
    """Connected groups of the points selected by `mask`. Zones are ranked by their peak |value|."""
    points, values = np.asarray(points, float), np.asarray(values, float)
    idx = np.nonzero(mask)[0]
    if not len(idx):
        return []
    lab, nlab = _components(points[idx], link_mm)
    zones = []
    for z in range(nlab):
        sel = idx[lab == z]
        if len(sel) < min_points:
            continue
        pk = sel[np.argmax(np.abs(values[sel]))]
        w = np.abs(values[sel]) + 1e-12
        zones.append({"kind": kind, "n_points": int(len(sel)),
                      "centroid_mm": [round(float(v), 2) for v in (points[sel] * w[:, None]).sum(0) / w.sum()],
                      "bbox_mm": {"min": [round(float(v), 2) for v in points[sel].min(0)], "max": [round(float(v), 2) for v in points[sel].max(0)]},
                      "peak": round(float(values[pk]), 4), "peak_at_mm": [round(float(v), 2) for v in points[pk]],
                      "mean": round(float(values[sel].mean()), 4),
                      "area_mm2": None if areas is None else round(float(np.asarray(areas)[sel].sum()), 2),
                      "_idx": sel})
    zones.sort(key=lambda z: -abs(z["peak"]))
    for i, z in enumerate(zones[:top]):
        z["id"] = f"{PREFIX.get(kind, kind[0].upper())}{i + 1}"
    return zones[:top]


def structural_zones(field, sigma_allow_mpa, link_mm, near_critical=0.8):
    """field = analysis_service 'field' (xyz_mm, vm_mpa). Failing zones where vm >= allowable; if nothing fails, the
    near-critical zones (vm >= 80 % of allowable) so the agent still sees where the margin is thinnest."""
    xyz, vm = np.asarray(field["xyz_mm"], float), np.asarray(field["vm_mpa"], float)
    fail = find_zones(xyz, vm, vm >= sigma_allow_mpa, link_mm, kind="structural")
    for z in fail:
        z["status"] = "failing"
    if fail:
        return fail, xyz, vm
    near = find_zones(xyz, vm, vm >= near_critical * sigma_allow_mpa, link_mm, kind="structural")
    for z in near:
        z["status"] = "near-critical"
    return near, xyz, vm


def fluid_zones(surface, link_mm, hi=0.8):
    """surface = decoded CFD surface array (cx,cy,cz,area,tx,ty,tz,p[,shear_flow_pa])."""
    S = np.asarray(surface, float)
    if not len(S):
        return []
    pts, area, p = S[:, 0:3], S[:, 3], S[:, 7]
    out = []
    pmax, pmin = float(p.max()), float(p.min())
    if pmax > 0:
        out += find_zones(pts, p, p >= hi * pmax, link_mm, area, kind="stagnation")
    if pmin < 0:
        out += find_zones(pts, p, p <= hi * pmin, link_mm, area, kind="suction")
    if S.shape[1] > 8:
        sh = S[:, 8]
        scale = float(np.abs(sh).max()) or 1.0
        out += find_zones(pts, sh, sh < -0.05 * scale, link_mm, area, kind="separated")
    for z in out:
        z["kind_name"] = z["kind"]
    return out


def _aabb_dist(p, bmin, bmax):
    d = np.maximum(np.maximum(np.asarray(bmin, float) - p, 0.0), p - np.asarray(bmax, float))
    return float(np.linalg.norm(d))


def couple(struct, fluid, surface, field_xyz, link_mm, supports=None, part_diag_mm=None, min_share=0.03):
    """One record per structural zone: the fluid zones overlapping it and the fluid force acting there.
    A zone close to a support with no local flow zone is a LOAD-PATH zone: the stress comes from the total fluid load carried to the
    support (e.g. a wing root in bending), not from a local flow feature. supports = [{'bbox_min', 'bbox_max'}] in mm."""
    S = np.asarray(surface, float)
    net = (S[:, 4:7] * S[:, 3:4]).sum(axis=0)
    w = np.linalg.norm(S[:, 4:7], axis=1) * S[:, 3]
    pc = (S[:, 0:3] * w[:, None]).sum(axis=0) / max(float(w.sum()), 1e-30)            # centre of pressure
    out = []
    for z in struct:
        c = np.asarray(z["centroid_mm"], float)
        r = max(float(np.linalg.norm(np.asarray(z["bbox_mm"]["max"]) - np.asarray(z["bbox_mm"]["min"]))) / 2, 3 * link_mm)
        near = np.linalg.norm(S[:, 0:3] - c, axis=1) <= r
        force = (S[near, 4:7] * S[near, 3:4]).sum(0) if near.any() else np.zeros(3)
        over = []
        for f in fluid:
            if f.get("_idx") is not None:
                share = float(np.linalg.norm((S[f["_idx"], 4:7] * S[f["_idx"], 3:4]).sum(axis=0))) / max(float(np.linalg.norm(net)), 1e-12)
                if share < min_share:
                    continue                         # a tiny patch with a big pressure carries almost no load: it cannot drive a failure
            fc = np.asarray(f["centroid_mm"], float)
            fr = max(float(np.linalg.norm(np.asarray(f["bbox_mm"]["max"]) - np.asarray(f["bbox_mm"]["min"]))) / 2, link_mm)
            if np.linalg.norm(fc - c) <= r + fr:
                over.append(f)
        driver = None
        if over:
            over.sort(key=lambda f: -abs(f["peak"]) * (f["area_mm2"] or 1.0))
            driver = over[0]["kind"]
        near_support = bool(supports) and part_diag_mm and min(_aabb_dist(c, s_["bbox_min"], s_["bbox_max"]) for s_ in supports) <= 0.12 * part_diag_mm
        if driver is None and near_support:
            driver = "load path (total load carried to the support)"
        out.append({"structural_zone": z["id"], "status": z.get("status"), "peak_vm_mpa": z["peak"], "at_mm": z["peak_at_mm"],
                    "fluid_zones": [f["id"] for f in over], "driver": driver or "not flow-driven", "near_support": bool(near_support),
                    "net_fluid_force_n": round(float(np.linalg.norm(net)), 4), "lever_arm_mm": round(float(np.linalg.norm(c - pc)), 1),
                    "local_fluid_force_n": [round(float(v), 4) for v in force], "local_pressure_pa": None if not near.any() else round(float(S[near, 7].mean()), 2),
                    "radius_mm": round(r, 1)})
    return out


def strip(zones):
    return [{k: v for k, v in z.items() if k != "_idx"} for z in zones]


def split_suspect(fluid, q_dyn_pa, limit=1.15):
    """Stagnation pressure is at most q (Cp = 1 in incompressible flow). Stagnation zones above limit*q are numerical spikes (sharp trailing edges,
    coarse mesh, unconverged flow): returned separately so they are not blamed for a failure."""
    ok, bad = [], []
    for f in fluid:
        (bad if f["kind"] == "stagnation" and q_dyn_pa and f["peak"] > limit * q_dyn_pa else ok).append(f)
    for f in bad:
        f["suspect"] = "peak pressure above the stagnation pressure: numerical spike (sharp edge / coarse mesh)"
    return ok, bad
