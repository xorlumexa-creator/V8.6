"""Region selection and local-edit geometry for the design chat (no LLM in here, so it can be tested against known answers).

A user draws a polygon on the 3D preview. This module turns it into
  * the part surface it covers (ray casting through the polygon),
  * an EDIT ZONE: a solid (frustum/prism through the polygon, or a box) that bounds where the design may change,
  * the MICRO-PART: the part cut to that zone (what the user is editing),
  * a composed script in which everything outside the zone is the untouched previous design and everything inside is the new one,
    so a local edit is geometrically guaranteed to stay local, and the result is a normal re-editable build123d script.

Camera convention = three.js: `view` = camera.matrixWorldInverse.elements, `projection` = camera.projectionMatrix.elements
(16 numbers, column-major), `width`/`height` = canvas size in pixels, polygon in pixels with the origin top-left.
"""
import base64
import math
import os
import re
import tempfile

import numpy as np


# ------------------------------------------------------------------------------------------------ tessellation
def tessellate(obj, tol=None):
    """(vertices (n,3), triangles (m,3) int) in mm. The tolerance follows the part size so big parts stay light."""
    bb = obj.bounding_box()
    diag = math.sqrt(bb.size.X ** 2 + bb.size.Y ** 2 + bb.size.Z ** 2)
    tol = tol or max(0.02, diag * 4e-4)
    verts, tris = obj.tessellate(tol, 0.3)
    return np.array([[v.X, v.Y, v.Z] for v in verts], float), np.array(tris, int)


def tri_corners(V, T):
    return V[T]                                              # (m, 3, 3)


# ------------------------------------------------------------------------------------------------ camera, rays, hits
def _mat(m16):
    return np.asarray(m16, float).reshape(4, 4).T


def pixel_rays(camera, px):
    """Origins and unit directions (world space) of the rays through pixel positions px (n,2). Works for perspective and orthographic cameras."""
    W, H = float(camera["width"]), float(camera["height"])
    inv = np.linalg.inv(_mat(camera["projection"]) @ _mat(camera["view"]))
    ndc = np.c_[2.0 * px[:, 0] / W - 1.0, 1.0 - 2.0 * px[:, 1] / H]
    one = np.ones(len(ndc))
    near = (inv @ np.c_[ndc, -one, one].T).T
    far = (inv @ np.c_[ndc, one, one].T).T
    pn, pf = near[:, :3] / near[:, 3:4], far[:, :3] / far[:, 3:4]
    d = pf - pn
    return pn, d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-30)


def points_in_polygon(pts, poly):
    """Even-odd rule, vectorised. pts (n,2), poly (k,2)."""
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi, xj, yj = poly[i, 0], poly[i, 1], poly[j, 0], poly[j, 1]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / np.where(yj - yi == 0, 1e-30, yj - yi) + xi)
        inside ^= cond
        j = i
    return inside


def polygon_is_simple(poly):
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    def cross(a, b, c, d):
        return ccw(a, c, d) != ccw(b, c, d) and ccw(a, b, c) != ccw(a, b, d)
    n = len(poly)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if cross(poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n]):
                return False
    return True


def ray_hits(origins, dirs, tris, chunk=1500):
    """Nearest and farthest hit of every ray with the triangles (Moller-Trumbore). Returns t_near, i_near, t_far, i_far (nan / -1 where no hit)."""
    R = len(origins)
    tn, tf = np.full(R, np.inf), np.full(R, -np.inf)
    inn, ifa = np.full(R, -1), np.full(R, -1)
    for s in range(0, len(tris), chunk):
        T = tris[s:s + chunk]
        e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]                     # (c,3)
        p = np.cross(dirs[:, None, :], e2[None, :, :])                    # (R,c,3)
        det = np.einsum("cj,rcj->rc", e1, p)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = origins[:, None, :] - T[None, :, 0, :]
        u = np.einsum("rcj,rcj->rc", tv, p) * inv
        q = np.cross(tv, e1[None, :, :])
        v = np.einsum("rj,rcj->rc", dirs, q) * inv
        t = np.einsum("cj,rcj->rc", e2, q) * inv
        hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-9)
        tt = np.where(hit, t, np.inf)
        k = tt.argmin(axis=1)
        tmin = tt[np.arange(R), k]
        upd = tmin < tn
        tn[upd], inn[upd] = tmin[upd], k[upd] + s
        tt2 = np.where(hit, t, -np.inf)
        k2 = tt2.argmax(axis=1)
        tmax = tt2[np.arange(R), k2]
        upd2 = tmax > tf
        tf[upd2], ifa[upd2] = tmax[upd2], k2[upd2] + s
    tn[~np.isfinite(tn)] = np.nan
    tf[~np.isfinite(tf)] = np.nan
    return tn, inn, tf, ifa


# ------------------------------------------------------------------------------------------------ zones
def zone_from_screen_polygon(tris, polygon_px, camera, mode="surface", depth_mm=None, margin_mm=None, max_samples=1800):
    poly = np.asarray(polygon_px, float).reshape(-1, 2)
    if len(poly) < 3:
        raise ValueError("the polygon needs at least 3 points")
    if not polygon_is_simple(poly):
        raise ValueError("the polygon crosses itself: draw it again without crossing lines")
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    area = 0.5 * abs(float(np.dot(poly[:, 0], np.roll(poly[:, 1], -1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], -1))))
    if area < 4.0:
        raise ValueError("the polygon is too small")
    step = max(math.sqrt(area / max_samples), 1.0)
    gx, gy = np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step))
    g = np.c_[gx.ravel(), gy.ravel()]
    g = g[points_in_polygon(g, poly)]
    if not len(g):
        raise ValueError("the polygon is too thin to sample")
    o, d = pixel_rays(camera, g)
    tn, inn, tf, ifa = ray_hits(o, d, tris)
    hit = ~np.isnan(tn)
    if hit.sum() < 3:
        raise ValueError("the polygon does not cover the part: draw it over the geometry you want to edit")
    n = d[hit].mean(axis=0)
    n /= np.linalg.norm(n)                                                  # view direction
    P_near = o[hit] + d[hit] * tn[hit, None]
    P_far = o[hit] + d[hit] * tf[hit, None]
    c = P_near.mean(axis=0)
    diag = float(np.linalg.norm(tris.reshape(-1, 3).max(axis=0) - tris.reshape(-1, 3).min(axis=0)))
    margin = margin_mm if margin_mm is not None else max(0.01 * diag, 0.3)
    dn = P_near @ n
    off_near = float(dn.min()) - margin
    if mode == "through":
        off_far = float((P_far @ n).max()) + margin
    else:
        ext = float(np.linalg.norm(P_near.max(axis=0) - P_near.min(axis=0)))
        off_far = float(dn.max()) + (depth_mm if depth_mm is not None else max(0.5 * ext, 2 * margin))
    # polygon corners on the near and far planes (exact for orthographic and perspective cameras)
    po, pd = pixel_rays(camera, poly)

    def at(off):
        z = po @ n
        s = (off - z) / np.maximum(pd @ n, 1e-12)
        return po + pd * s[:, None]
    near_pts, far_pts = at(off_near), at(off_far)
    tri_ids = np.unique(inn[hit])
    return {"kind": "loft", "near": near_pts.tolist(), "far": far_pts.tolist(), "view_dir": n.tolist(),
            "mode": mode, "margin_mm": round(margin, 3)}, {"n_hits": int(hit.sum()), "n_samples": int(len(g)), "triangle_ids": tri_ids.tolist(),
                                                           "hit_points_mm": P_near[:: max(1, len(P_near) // 400)].round(3).tolist()}


def zone_from_polygon_3d(points, depth_mm=5.0):
    P = np.asarray(points, float).reshape(-1, 3)
    if len(P) < 3:
        raise ValueError("the polygon needs at least 3 points")
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c)
    n = vt[2] / np.linalg.norm(vt[2])
    return {"kind": "loft", "near": (P - n * depth_mm).tolist(), "far": (P + n * depth_mm).tolist(), "view_dir": n.tolist(),
            "mode": "through", "margin_mm": 0.0}


def zone_from_bbox(lo, hi):
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    if (hi - lo).min() <= 0:
        raise ValueError("the box needs a positive size on all three axes")
    return {"kind": "box", "min": [float(v) for v in lo], "max": [float(v) for v in hi]}


def build_zone(spec):
    """The zone as a build123d solid."""
    from build123d import Box, Pos, Solid, Vector, Wire
    if spec["kind"] == "box":
        lo, hi = np.array(spec["min"]), np.array(spec["max"])
        c, s = (lo + hi) / 2, hi - lo
        return Pos(*c) * Box(*s)
    mk = lambda pts: Wire.make_polygon([Vector(*p) for p in pts], close=True)
    z = Solid.make_loft([mk(spec["near"]), mk(spec["far"])], True)
    if not z.is_valid or z.volume < 1e-6:
        raise ValueError("the drawn region does not form a valid solid: simplify the polygon")
    return z


def zone_script(specs, name="_zone"):
    """build123d source that rebuilds the union of the zones as `name` (used inside the composed script)."""
    out = []
    for i, s in enumerate(specs):
        if s["kind"] == "box":
            lo, hi = np.array(s["min"]), np.array(s["max"])
            c, sz = (lo + hi) / 2, hi - lo
            out.append(f"{name}_{i} = Pos({c[0]:.5g}, {c[1]:.5g}, {c[2]:.5g}) * Box({sz[0]:.5g}, {sz[1]:.5g}, {sz[2]:.5g})")
        else:
            near = ", ".join("Vector(%.12g, %.12g, %.12g)" % tuple(p) for p in s["near"])
            far = ", ".join("Vector(%.12g, %.12g, %.12g)" % tuple(p) for p in s["far"])
            out.append(f"{name}_{i} = Solid.make_loft([Wire.make_polygon([{near}], close=True), Wire.make_polygon([{far}], close=True)], True)")
    out.append(f"{name} = {name}_0" + "".join(f" + {name}_{i}" for i in range(1, len(specs))))
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ micro-part, faces
def stl_b64(obj):
    from build123d import export_stl
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.stl")
        export_stl(obj, p, tolerance=0.05, angular_tolerance=0.2)
        return base64.b64encode(open(p, "rb").read()).decode()


def _vol(shape):
    try:
        return float(shape.volume) if shape is not None else 0.0
    except Exception:
        return 0.0


def micro_part(obj, zone_solid):
    """The part cut to the zone: what the user is editing."""
    try:
        m = obj & zone_solid
    except Exception as e:
        raise ValueError(f"could not cut the part to the region: {e}")
    v = _vol(m)
    if v < 1e-6:
        raise ValueError("the region contains no material of the part: draw it over the part, or use depth 'through'")
    bb = m.bounding_box()
    try:
        faces = list(m.faces())
        types = {}
        for f in faces:
            types[str(f.geom_type)] = types.get(str(f.geom_type), 0) + 1
        area = float(sum(f.area for f in faces))
    except Exception:
        faces, types, area = [], {}, 0.0
    return m, {"volume_mm3": round(v, 3), "bbox_mm": {"min": [round(bb.min.X, 3), round(bb.min.Y, 3), round(bb.min.Z, 3)],
                                                      "max": [round(bb.max.X, 3), round(bb.max.Y, 3), round(bb.max.Z, 3)]},
                "faces": len(faces), "face_types": types, "area_mm2": round(area, 2)}


def faces_in_zone(obj, zone_solid, describe_faces):
    """Indices (into describe_faces) of the part's B-rep faces whose centre lies in the zone, and those that touch it."""
    inside, touching = [], []
    zb = zone_solid.bounding_box()
    for i, d in enumerate(describe_faces):
        c = d["center"]
        try:
            if zone_solid.is_inside(__import__("build123d").Vector(*c)):
                inside.append(i)
        except Exception:
            pass
        lo, hi = d["bbox_min"], d["bbox_max"]
        if all(lo[k] <= [zb.max.X, zb.max.Y, zb.max.Z][k] and hi[k] >= [zb.min.X, zb.min.Y, zb.min.Z][k] for k in range(3)):
            touching.append(i)
    return inside, touching


# ------------------------------------------------------------------------------------------------ composition + diff
def compose_local_edit(base_script, new_script, specs, rename):
    """One re-editable script: the previous design outside the zone, the new design inside it. `rename(script, name)` renames `result`."""
    return (
        "from build123d import *\n\n"
        "# --- previous design ---\n" + rename(base_script, "_base_result") + "\n_base_result = as_solid(_base_result)\n\n"
        "# --- edited design: only the part inside the edit zone is kept ---\n" + rename(new_script, "_new_result") + "\n_new_result = as_solid(_new_result)\n\n"
        "# --- edit zone drawn by the user ---\n" + zone_script(specs) + "\n\n"
        "# --- outside the zone: untouched previous design; inside: the edit ---\n"
        "result = (_base_result - _zone) + (_new_result & _zone)\n")


def _cut(a, b):
    try:
        return a - b
    except Exception:
        return None


def diff_report(old, new, zone=None, density_g_cm3=None):
    vo, vn = _vol(old), _vol(new)
    added, removed = _cut(new, old), _cut(old, new)
    va, vr = _vol(added), _vol(removed)
    rep = {"volume_old_mm3": round(vo, 2), "volume_new_mm3": round(vn, 2), "added_mm3": round(va, 2), "removed_mm3": round(vr, 2),
           "volume_change_pct": None if vo <= 0 else round(100.0 * (vn - vo) / vo, 3)}
    for k, s in (("added_bbox_mm", added), ("removed_bbox_mm", removed)):
        try:
            b = s.bounding_box()
            rep[k] = {"min": [round(b.min.X, 2), round(b.min.Y, 2), round(b.min.Z, 2)], "max": [round(b.max.X, 2), round(b.max.Y, 2), round(b.max.Z, 2)]} if _vol(s) > 1e-6 else None
        except Exception:
            rep[k] = None
    if density_g_cm3:
        rep["mass_old_g"], rep["mass_new_g"] = round(vo * density_g_cm3 * 1e-3, 3), round(vn * density_g_cm3 * 1e-3, 3)
        rep["mass_change_g"] = round(rep["mass_new_g"] - rep["mass_old_g"], 3)
    if zone is not None:
        out_a, out_r = _vol(_cut(added, zone)) if added is not None else 0.0, _vol(_cut(removed, zone)) if removed is not None else 0.0
        rep["changed_outside_zone_mm3"] = round(out_a + out_r, 4)
        rep["local"] = (out_a + out_r) <= max(1e-3 * vo, 1e-3)
    return rep


# ------------------------------------------------------------------------------------------------ one entry point for every region type
def region_from_spec(obj, spec, describe_faces=None, tris=None, include_micro_stl=False, index=0):
    """spec types: screen_polygon {polygon_px, camera, mode: surface|through, depth_mm}, polygon_3d {points, depth_mm}, bbox {min, max},
    faces {face_ids (indices into describe_faces), margin_mm}. A spec that already has a 'zone' (returned earlier by this function) is reused.
    Returns the region record: zone (for composing), micro-part stats, faces, hit info."""
    rid = spec.get("id") or f"R{index + 1}"
    info = {}
    if spec.get("zone"):
        zone = spec["zone"]
    else:
        t = spec.get("type")
        if t == "screen_polygon":
            if tris is None:
                V, T = tessellate(obj)
                tris = tri_corners(V, T)
            zone, info = zone_from_screen_polygon(tris, spec["polygon_px"], spec["camera"], spec.get("mode", "surface"), spec.get("depth_mm"), spec.get("margin_mm"))
        elif t == "polygon_3d":
            zone = zone_from_polygon_3d(spec["points"], float(spec.get("depth_mm", 5.0)))
        elif t == "bbox":
            zone = zone_from_bbox(np.array(spec["min"], float), np.array(spec["max"], float))
        elif t == "faces":
            if not describe_faces:
                raise ValueError("face regions need the face list of the part")
            ids = [int(i) for i in spec["face_ids"]]
            if not ids or any(i < 0 or i >= len(describe_faces) for i in ids):
                raise ValueError("face_ids out of range")
            m = float(spec.get("margin_mm", 1.0))
            lo = np.min([describe_faces[i]["bbox_min"] for i in ids], axis=0) - m
            hi = np.max([describe_faces[i]["bbox_max"] for i in ids], axis=0) + m
            zone = zone_from_bbox(lo, hi)
        else:
            raise ValueError(f"unknown region type {t!r}: use screen_polygon, polygon_3d, bbox or faces")
    zs = build_zone(zone)
    micro, stats = micro_part(obj, zs)
    rec = {"id": rid, "type": spec.get("type", "zone"), "zone": zone, "micro": stats, "bbox_mm": stats["bbox_mm"]}
    rec.update({k: v for k, v in info.items() if k != "hit_points_mm"})
    if info.get("hit_points_mm"):
        rec["surface_points_mm"] = info["hit_points_mm"]
    if describe_faces:
        inside, touching = faces_in_zone(obj, zs, describe_faces)
        rec["faces_in_zone"], rec["faces_touching_zone"] = inside, touching
    if include_micro_stl:
        rec["micro_stl_base64"] = stl_b64(micro)
    return rec, zs, micro
