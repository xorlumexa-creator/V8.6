"""LOGE engine: skeleton + fields + exact interfaces -> watertight solid, with local regeneration and verification.

  skeleton  -> soft-min accumulators on a grid (cached)      -> body field
  body field -> skin / graded TPMS lattice / interface keep-out -> final field
  final field -> marching cubes -> Manifold mesh -> + pads - voids (exact interface geometry, mesh Booleans)
  deliverables: STL / 3MF (organic body + interfaces), STEP (exact interface components), a report with the checks

Kernel note: this implementation evaluates the fields on a dense numpy grid and meshes with marching cubes + Manifold. The same
spec could be driven through a sparse kernel (OpenVDB / PicoGK) behind the same OrganicEngine interface.
"""
import copy
import math
import os
import time

import manifold3d as M
import numpy as np
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes

from . import fields as F
from .skeleton import Skeleton, SkeletonError, affected_bbox, apply_ops

CLIP = 15.0
MAX_VOXELS = int(os.environ.get("LOGE_MAX_VOXELS", "12000000"))      # grid cap: ~16 bytes per voxel are cached per engine, peak memory is ~4x that


class EngineError(ValueError):
    pass


def _writable(a, dt):
    return np.array(a, dt, order="C", copy=True)


def _manifold(verts, faces):
    m = M.Manifold(M.Mesh(vert_properties=_writable(verts, np.float32), tri_verts=_writable(faces, np.uint32)))
    if m.status() != M.Error.NoError or m.is_empty():
        raise EngineError(f"the mesh is not a closed manifold ({m.status()})")
    return m


def _mesh_of(m):
    mesh = m.to_mesh()
    return np.array(mesh.vert_properties[:, :3], float), np.array(mesh.tri_verts, int)


def _rot_z_to(axis):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    z = np.array([0, 0, 1.0])
    v, c = np.cross(z, axis), float(z @ axis)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1, -1])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _segments_for_circle(r, tol):
    return int(min(max(math.ceil(math.pi / math.acos(max(1 - tol / max(r, 1e-6), -1 + 1e-9))), 24), 720))


def cyl_manifold(center, axis, r, length, tol=0.01):
    n = _segments_for_circle(r, tol)
    cyl = M.Manifold.cylinder(float(length), float(r), float(r), n, True)
    return cyl.transform(np.c_[_rot_z_to(axis), np.asarray(center, float)]), n


def box_manifold(center, axes, size):
    """axes = 3x3 rows (unit vectors) of the box's local x, y, z in world coordinates."""
    b = M.Manifold.cube([float(s) for s in size], True)
    return b.transform(np.c_[np.asarray(axes, float).T, np.asarray(center, float)])


# ====================================================================================================== interfaces (exact geometry)
class Interface:
    """An exact mechanical interface. The B-rep is authoritative; the mesh primitives are generated from the same parameters with a
    chord error well below the tolerance. Types: bearing_seat, hole, threaded_hole, boss, flat_pad."""

    def __init__(self, spec):
        self.spec = dict(spec)
        self.id = spec.get("id", spec["type"])
        self.type = spec["type"]
        self.c = np.array(spec.get("center", spec.get("origin")), float)
        ax = spec.get("axis", spec.get("normal", [0, 0, 1]))
        self.axis = np.array(ax, float) / np.linalg.norm(ax)                   # outward normal of the mating face
        self.tol = float(spec.get("tolerance_mm", 0.02))
        if self.type == "threaded_hole":
            d, p = float(spec["diameter"]), float(spec.get("pitch", 1.0))
            self.bore_d = d - 1.0825 * p                                       # minor diameter (thread is a callout, not modelled)
        else:
            self.bore_d = float(spec.get("diameter", 0)) if self.type in ("bearing_seat", "hole") else 0.0
        self.depth = float(spec.get("depth", 10.0))
        self.boss_d = float(spec.get("boss_diameter", 0) or 0)
        self.pad_len = float(spec.get("pad_depth", self.depth + 4.0))
        if self.type == "flat_pad":
            self.size = [float(v) for v in spec.get("size", [20, 20])]
            self.thick = float(spec.get("thickness", 3.0))
        if self.type in ("bearing_seat", "hole", "threaded_hole") and self.bore_d <= 0:
            raise EngineError(f"interface {self.id}: diameter missing")

    def _plane_axes(self):
        ref = np.array([1.0, 0, 0]) if abs(self.axis[0]) < 0.9 else np.array([0, 1.0, 0])
        u = np.cross(self.axis, ref)
        u /= np.linalg.norm(u)
        return u, np.cross(self.axis, u)

    def pad(self):
        if self.type == "flat_pad":
            u, v = self._plane_axes()
            ctr = self.c - self.axis * self.thick / 2
            return box_manifold(ctr, [u, v, self.axis], [self.size[0], self.size[1], self.thick])
        d = self.boss_d or (self.bore_d + 2 * float(self.spec.get("wall", 4.0)) if self.bore_d else 0)
        if d <= 0:
            return None
        m, _ = cyl_manifold(self.c - self.axis * self.pad_len / 2, self.axis, d / 2, self.pad_len, self.tol)
        return m

    def void(self):
        if not self.bore_d:
            return None
        L = self.depth + 1.0
        m, n = cyl_manifold(self.c - self.axis * (self.depth / 2 - 0.5), self.axis, self.bore_d / 2, L, self.tol / 2)
        self.segments = n
        return m

    def trim(self):
        """Body material beyond the mating face (inside the pad footprint) is removed first, so the pad's outer face is the flat mating surface."""
        if not self.spec.get("trim", self.type in ("bearing_seat", "flat_pad")):
            return None
        if self.type == "flat_pad":
            u, v = self._plane_axes()
            return box_manifold(self.c + self.axis * 15.0, [u, v, self.axis], [self.size[0], self.size[1], 30.0])
        d = self.boss_d or (self.bore_d + 2 * float(self.spec.get("wall", 4.0)))
        m, _ = cyl_manifold(self.c + self.axis * 15.0, self.axis, d / 2, 30.0, self.tol)
        return m

    def keepout(self):
        """(centre, axis, radius, half length): inside it the body stays solid (no lattice, no hollow)."""
        r = (self.boss_d / 2 if self.boss_d else (self.bore_d / 2 + float(self.spec.get("wall", 4.0)) if self.bore_d else max(self.size) / 2 if self.type == "flat_pad" else 0)) + 1.5
        L = (self.pad_len if self.type != "flat_pad" else self.thick) + 1.5
        return self.c - self.axis * (L / 2 - 1.0), self.axis, r, L / 2

    def brep_step_solid(self):
        """Exact B-rep of the interface component (collar with a true bore, or the pad) via build123d."""
        from build123d import Box, Cylinder, Plane, Pos
        pl = Plane(origin=tuple(self.c - self.axis * self.pad_len / 2), z_dir=tuple(self.axis))
        if self.type == "flat_pad":
            u, v = self._plane_axes()
            pl = Plane(origin=tuple(self.c - self.axis * self.thick / 2), x_dir=tuple(u), z_dir=tuple(self.axis))
            return pl * Box(self.size[0], self.size[1], self.thick)
        d = self.boss_d or (self.bore_d + 2 * float(self.spec.get("wall", 4.0)))
        body = pl * Cylinder(d / 2, self.pad_len)
        if self.bore_d:
            body = body - Plane(origin=tuple(self.c - self.axis * self.depth / 2), z_dir=tuple(self.axis)) * Cylinder(self.bore_d / 2, self.depth + 0.0)
        return body

    def verify(self, verts):
        """Measure the finished mesh against the nominal dimension."""
        out = {"id": self.id, "type": self.type, "tolerance_mm": self.tol}
        rel = verts - self.c
        h = rel @ self.axis
        if self.bore_d:
            radial = np.linalg.norm(rel - np.outer(h, self.axis), axis=1)
            rn = self.bore_d / 2
            sel = (h < 0.3) & (h > -self.depth - 0.3) & (np.abs(radial - rn) < 0.05)      # the bore wall is made of long triangles: its vertices sit on the rims
            if sel.sum() < 8:
                out.update({"ok": False, "reason": "no bore wall found in the finished mesh (interface not on the body?)"})
                return out
            dev = np.abs(radial[sel] - rn)
            n = getattr(self, "segments", 64)
            sag = rn * (1 - math.cos(math.pi / n))                                       # the true error between two vertices of the polygon
            foot = radial < (self.boss_d / 2 - 0.1 if self.boss_d else rn + 2.0)
            protrusion = float(h[foot].max()) if foot.any() else 0.0                    # nothing may stand proud of the mating face inside the footprint
            face_v = foot & (h > -0.3)
            flat = float(np.abs(h[face_v]).max()) if face_v.sum() >= 4 else None
            out.update({"nominal_diameter_mm": round(self.bore_d, 4), "measured_diameter_mm": round(2 * float(radial[sel].mean()), 4),
                        "max_vertex_deviation_mm": round(float(dev.max()), 5), "chord_error_bound_mm": round(sag, 5), "rim_vertices": int(sel.sum()),
                        "mating_face_flatness_mm": None if flat is None else round(flat, 5), "protrusion_beyond_face_mm": round(protrusion, 5),
                        "ok": bool(dev.max() <= self.tol and sag <= self.tol and protrusion <= self.tol and (flat is None or flat <= self.tol))})
        elif self.type == "flat_pad":
            sel = np.abs(h) < 0.05
            n = int(sel.sum())
            out.update({"max_plane_deviation_mm": round(float(np.abs(h[sel]).max()) if n else 0.0, 5), "face_vertices": n, "ok": bool(n >= 4 and np.abs(h[sel]).max() <= self.tol)})
        else:
            out["ok"] = True
        return out


# ====================================================================================================== the engine
class OrganicEngine:
    def __init__(self, spec, density_g_cm3=None):
        self.spec = spec
        self.sk = Skeleton.from_dict(spec)
        if not self.sk.ok():
            raise EngineError("invalid skeleton: " + "; ".join(self.sk.errors))
        self.density = density_g_cm3
        self.interfaces = [Interface(i) for i in spec.get("interfaces", [])]
        self.cache = None
        self.last = None

    # ------------------------------------------------------------------ grid
    def _plan(self, sk):
        res = self.spec.get("resolution", {})
        k = max(sk.blend_mm, 0.2)
        skin = float((self.spec.get("lattice") or {}).get("skin_mm", 0) or (self.spec.get("skin") or {}).get("thickness") or 0)
        extra = [r["radius"] for r in self.spec.get("reinforce", [])]
        margin = 6 * k + skin + (max(extra) if extra else 0)
        lo, hi = sk.bbox(margin)
        for r in self.spec.get("reinforce", []):
            c = sk.pos(r["node"])
            lo, hi = np.minimum(lo, c - r["radius"] - margin), np.maximum(hi, c + r["radius"] + margin)
        diag = float(np.linalg.norm(hi - lo))
        rmins = [min(sk.radii(b)) - sk.wall(b) if sk.wall(b) else min(sk.radii(b)) for b in sk.branches]
        h = float(res.get("voxel_mm") or max(0.3 * min(rmins), diag / 180.0))
        while True:
            dims = np.ceil((hi - lo) / h).astype(int) + 1
            if np.prod(dims.astype(float)) <= MAX_VOXELS:
                break
            h *= 1.08
        return {"origin": lo, "h": h, "dims": dims, "k": k}

    def _idx(self, grid, lo, hi):
        o, h, dims = grid["origin"], grid["h"], grid["dims"]
        a = np.maximum(np.floor((lo - o) / h).astype(int), 0)
        b = np.minimum(np.ceil((hi - o) / h).astype(int) + 1, dims)
        return a, b

    def _add_segment(self, acc, a0, grid, p0, p1, r0, r1):
        """acc covers global indices [a0, a0+acc.shape); add one round cone's soft term."""
        h, o, k = grid["h"], grid["origin"], grid["k"]
        reach = max(r0, r1) + CLIP * k * 0.55
        lo, hi = np.minimum(p0, p1) - reach, np.maximum(p0, p1) + reach
        i0, i1 = self._idx(grid, lo, hi)
        i0, i1 = np.maximum(i0, a0), np.minimum(i1, a0 + np.array(acc.shape))
        if np.any(i1 <= i0):
            return
        gx, gy, gz = (np.arange(i0[j], i1[j]) * h + o[j] for j in range(3))
        P = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
        d = F.round_cone(P, p0, p1, r0, r1).astype(np.float64)
        t = np.exp(-np.clip(d / k, -CLIP, CLIP)).reshape(i1 - i0)
        sl = tuple(slice(i0[j] - a0[j], i1[j] - a0[j]) for j in range(3))
        acc[sl] += t

    def _inner_segments(self, sk, bid):
        """Cavity of a hollow branch; open ends are extended past the node so the bore breaks through."""
        segs = sk.segments(bid)
        w = sk.wall(bid)
        op = sk.branches[bid].get("open_ends", ["a", "b"] if sk.branches[bid].get("role") == "channel" else [])
        out = []
        for i, (p0, p1, r0, r1) in enumerate(segs):
            p0, p1 = np.array(p0), np.array(p1)
            d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
            if i == 0 and "a" in op:
                p0 = p0 - d * (r0 + 2.0)
            if i == len(segs) - 1 and "b" in op:
                p1 = p1 + d * (r1 + 2.0)
            out.append((p0, p1, r0 - w, r1 - w))
        return out

    def _accumulate(self, sk, grid, a0, shape, only=None):
        acc_o, acc_i = np.zeros(shape), np.zeros(shape)
        for bid in sk.branches:
            if only is not None and bid not in only:
                continue
            for p0, p1, r0, r1 in sk.segments(bid):
                self._add_segment(acc_o, a0, grid, p0, p1, r0, r1)
            if sk.wall(bid):
                for p0, p1, r0, r1 in self._inner_segments(sk, bid):
                    self._add_segment(acc_i, a0, grid, p0, p1, r0, r1)
        for r in self.spec.get("reinforce", []):                                 # local reinforcement: a blended sphere at a node
            c = sk.pos(r["node"])
            self._add_segment(acc_o, a0, grid, c, c + np.array([1e-3, 0, 0]), r["radius"], r["radius"])
        return acc_o, acc_i

    # ------------------------------------------------------------------ field assembly
    def _assemble(self, acc_o, acc_i, grid, sk):
        k, h, o = grid["k"], grid["h"], grid["origin"]
        d_body = F.soft_value(np.maximum(acc_o, 1e-30), k)
        hollow = any(sk.wall(b) for b in sk.branches)
        if hollow:
            d_in = F.soft_value(np.maximum(acc_i, 1e-30), k)
            d_in = np.where(acc_i > 1e-12, d_in, 50 * k).astype(np.float32)
            d_body = np.maximum(d_body, -d_in)
        spec = self.spec
        skin_t = float((spec.get("skin") or {}).get("thickness") or 0)
        lat = spec.get("lattice")
        out = d_body
        if skin_t:
            out = F.shell(d_body, skin_t)
        if lat:
            st = float(lat.get("skin_mm", 1.5))
            kind = lat.get("type", "gyroid")
            if kind not in F.TPMS:
                raise EngineError(f"unknown lattice type {kind!r}: use {sorted(F.TPMS)}")
            skin = F.shell(d_body, st)
            out = np.empty_like(d_body)
            step = 12
            region = lat.get("region")
            for i in range(0, d_body.shape[0], step):
                sl = slice(i, min(i + step, d_body.shape[0]))
                gx = np.arange(sl.start, sl.stop) * h + o[0]
                gy, gz = np.arange(d_body.shape[1]) * h + o[1], np.arange(d_body.shape[2]) * h + o[2]
                P = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
                tp = F.tpms_sheet(P, kind, lat.get("cell_mm"), lat.get("thickness_mm"), 6.0, 0.8).reshape(d_body[sl].shape)
                inner = np.maximum(d_body[sl] + st, tp)
                fill = np.minimum(skin[sl], inner)
                if isinstance(region, dict) and "box" in region:
                    lo_b, hi_b = np.array(region["box"]["min"], float), np.array(region["box"]["max"], float)
                    inside = np.all((P >= lo_b) & (P <= hi_b), axis=1).reshape(fill.shape)
                    fill = np.where(inside, fill, d_body[sl])
                out[sl] = fill
        for it in self.interfaces:                                               # interface-aware masking: solid material around exact interfaces
            c, ax, r, hl = it.keepout()
            for i in range(0, d_body.shape[0], 12):
                sl = slice(i, min(i + 12, d_body.shape[0]))
                gx = np.arange(sl.start, sl.stop) * h + o[0]
                gy, gz = np.arange(d_body.shape[1]) * h + o[1], np.arange(d_body.shape[2]) * h + o[2]
                P = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
                kd = F.cylinder(P, c, ax, r, hl).reshape(d_body[sl].shape)
                out[sl] = np.minimum(out[sl], np.maximum(d_body[sl], kd))
        return out

    # ------------------------------------------------------------------ meshing + consolidation
    def _mesh(self, field, grid):
        h = grid["h"]
        padded = np.pad(field, 1, constant_values=float(max(field.max(), 1.0)))
        v, f, _, _ = marching_cubes(padded, level=0.0, spacing=(h, h, h), allow_degenerate=False)
        v = v + grid["origin"] - h
        tm = trimesh.Trimesh(v, f, process=True)
        tm.update_faces(tm.nondegenerate_faces())
        tm.remove_unreferenced_vertices()
        it = int(self.spec.get("resolution", {}).get("smooth_iterations", 4))
        if it > 0 and len(tm.vertices):
            trimesh.smoothing.filter_taubin(tm, iterations=it)
        if not tm.is_watertight:
            trimesh.repair.fill_holes(tm)
        return _manifold(tm.vertices, tm.faces)

    def _consolidate(self, organic):
        m, notes = organic, []
        for it in self.interfaces:
            tr = it.trim()
            if tr is not None:
                m = m - tr
        for it in self.interfaces:
            pad = it.pad()
            if pad is not None:
                m = m + pad
        for it in self.interfaces:
            vd = it.void()
            if vd is not None:
                m = m - vd
        return m

    def _checks(self, m, field, grid, wall_limit):
        v, f = _mesh_of(m)
        tm = trimesh.Trimesh(v, f, process=False)
        comps = m.decompose()
        rep = {"watertight": bool(tm.is_watertight), "volume_mm3": round(float(m.volume()), 3), "area_mm2": round(float(m.surface_area()), 2),
               "triangles": int(len(f)), "components": len(comps), "genus": int(m.genus()) if len(comps) == 1 else None,
               "bbox_mm": {"min": np.round(v.min(axis=0), 2).tolist(), "max": np.round(v.max(axis=0), 2).tolist()}}
        if self.density:
            rep["mass_g"] = round(rep["volume_mm3"] * self.density * 1e-3, 3)
        rep["interfaces"] = [it.verify(v) for it in self.interfaces]
        if wall_limit:
            rep["wall"] = self.wall_report(field, grid["h"], wall_limit)
        return rep

    @staticmethod
    def wall_report(field, h, limit):
        """Thin-wall check by morphological opening with a ball of radius limit/2 (Euclidean distance transform): volume that does not survive is thinner than `limit`."""
        solid = field < 0
        stride = max(1, int(round(0.5 * limit / h / 3)))                       # coarsen big grids to stay fast
        if stride > 1:
            solid = solid[::stride, ::stride, ::stride]
        hh = h * stride
        vol = int(solid.sum())
        if vol == 0:
            return {"limit_mm": limit, "thin_volume_pct": 0.0}
        r = limit / 2.0
        core = ndimage.distance_transform_edt(solid, sampling=hh) >= r
        opened = ndimage.distance_transform_edt(~core, sampling=hh) <= r
        thin = int((solid & ~opened).sum())
        return {"limit_mm": limit, "thin_volume_pct": round(100.0 * thin / vol, 3), "resolution_mm": round(hh, 3)}

    # ------------------------------------------------------------------ public
    def build(self, wall_limit=None):
        t0 = time.time()
        sk = self.sk
        grid = self._plan(sk)
        shape = tuple(grid["dims"])
        t1 = time.time()
        acc_o, acc_i = self._accumulate(sk, grid, np.zeros(3, int), shape)
        t2 = time.time()
        field = self._assemble(acc_o, acc_i, grid, sk)
        organic = self._mesh(field, grid)
        t3 = time.time()
        final = self._consolidate(organic)
        rep = self._checks(final, field, grid, wall_limit)
        warns = list(sk.warnings)
        for it, ch in zip(self.interfaces, rep["interfaces"]):
            if not ch.get("ok"):
                warns.append(f"interface {it.id}: " + (ch.get("reason") or f"dimension check failed ({ch})"))
        if not rep["watertight"]:
            warns.append("the final mesh is not watertight")
        h = grid["h"]
        mins = min(min(sk.radii(b)) - sk.wall(b) if sk.wall(b) else min(sk.radii(b)) for b in sk.branches)
        if mins < 2.5 * h:
            warns.append(f"the thinnest branch ({mins:.2f} mm) is only {mins / h:.1f} voxels wide: lower resolution.voxel_mm for a faithful surface")
        rep.update({"voxel_mm": round(h, 4), "grid": [int(v) for v in shape], "skeleton_hash": sk.hash(), "blend_mm": sk.blend_mm, "warnings": warns,
                    "timings_s": {"plan": round(t1 - t0, 2), "fields": round(t2 - t1, 2), "mesh": round(t3 - t2, 2), "consolidate_checks": round(time.time() - t3, 2),
                                  "total": round(time.time() - t0, 2)}})
        self.cache = {"grid": grid, "acc_o": acc_o, "acc_i": acc_i, "sk": sk.copy(), "reinforce": copy.deepcopy(self.spec.get("reinforce") or [])}
        self.last = {"manifold": final, "report": rep, "field": field}
        return rep

    def regenerate(self, new_spec, wall_limit=None):
        """Apply a changed spec reusing the cached field accumulators: only the neighbourhood of the changed branches is re-evaluated."""
        if self.cache is None:
            self.spec, self.sk = new_spec, Skeleton.from_dict(new_spec)
            self.interfaces = [Interface(i) for i in new_spec.get("interfaces", [])]
            return self.build(wall_limit)
        t0 = time.time()
        old = self.cache["sk"]
        new = Skeleton.from_dict(new_spec)
        if not new.ok():
            raise EngineError("invalid skeleton: " + "; ".join(new.errors))
        self.spec, self.interfaces = new_spec, [Interface(i) for i in new_spec.get("interfaces", [])]
        grid = self.cache["grid"]
        changed = [b for b in new.branches if b not in old.branches or old.branch_hash(b) != new.branch_hash(b)]
        removed = [b for b in old.branches if b not in new.branches]
        blend_changed = abs(old.blend_mm - new.blend_mm) > 1e-9
        # the cached grid can be reused when the new geometry still fits inside it with a safe margin (the grid was planned with 6 blend lengths)
        need_lo, need_hi = new.bbox(3 * grid["k"] + float((new_spec.get("lattice") or {}).get("skin_mm", 0) or 0))
        for r in new_spec.get("reinforce", []):
            c = new.pos(r["node"])
            need_lo, need_hi = np.minimum(need_lo, c - r["radius"] - 3 * grid["k"]), np.maximum(need_hi, c + r["radius"] + 3 * grid["k"])
        g_lo, g_hi = grid["origin"], grid["origin"] + (grid["dims"] - 1) * grid["h"]
        res_changed = bool(new_spec.get("resolution", {}).get("voxel_mm")) and abs(float(new_spec["resolution"]["voxel_mm"]) - grid["h"]) > 1e-9
        reinforce_changed = (new_spec.get("reinforce") or []) != self.cache.get("reinforce", [])      # the cached accumulators include the reinforcement spheres
        if blend_changed or res_changed or reinforce_changed or np.any(need_lo < g_lo) or np.any(need_hi > g_hi):
            self.sk = new                                                      # build() reads self.sk: without this a full rebuild re-meshed the OLD skeleton
            rep = self.build(wall_limit)
            rep["regeneration"] = {"mode": "full", "reason": "blend, resolution, reinforcement or the geometry's extent changed beyond the cached grid"}
            return rep
        box = affected_bbox(old, new, changed, removed, 6 * grid["k"])
        acc_o, acc_i = self.cache["acc_o"], self.cache["acc_i"]
        if box is not None:
            a, b = self._idx(grid, box[0], box[1])
            shape = tuple(b - a)
            ao, ai = self._accumulate(new, grid, a, shape)                         # exact recompute of the block (no add/subtract cancellation)
            sl = tuple(slice(a[j], b[j]) for j in range(3))
            acc_o[sl], acc_i[sl] = ao, ai
        t1 = time.time()
        field = self._assemble(acc_o, acc_i, grid, new)
        organic = self._mesh(field, grid)
        final = self._consolidate(organic)
        rep = self._checks(final, field, grid, wall_limit)
        rep.update({"voxel_mm": round(grid["h"], 4), "grid": [int(v) for v in grid["dims"]], "skeleton_hash": new.hash(), "blend_mm": new.blend_mm, "warnings": list(new.warnings),
                    "regeneration": {"mode": "local", "changed_branches": changed, "removed_branches": removed,
                                     "block_voxels": int(np.prod(b - a)) if box is not None else 0, "total_voxels": int(np.prod(grid["dims"])),
                                     "field_update_s": round(t1 - t0, 2)},
                    "timings_s": {"total": round(time.time() - t0, 2)}})
        self.cache["sk"], self.sk = new.copy(), new
        self.cache["reinforce"] = copy.deepcopy(new_spec.get("reinforce") or [])
        self.last = {"manifold": final, "report": rep, "field": field}
        return rep

    # ------------------------------------------------------------------ deliverables
    def mesh(self):
        v, f = _mesh_of(self.last["manifold"])
        return trimesh.Trimesh(v, f, process=False)

    def stl_bytes(self):
        return trimesh.exchange.export.export_mesh(self.mesh(), None, file_type="stl")

    def threemf_bytes(self):
        return trimesh.exchange.export.export_mesh(self.mesh(), None, file_type="3mf")

    def interfaces_step_bytes(self):
        import os
        import tempfile
        from build123d import Compound, export_step
        solids = [it.brep_step_solid() for it in self.interfaces]
        if not solids:
            return None
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "i.step")
            export_step(Compound(solids), p)
            return open(p, "rb").read()
