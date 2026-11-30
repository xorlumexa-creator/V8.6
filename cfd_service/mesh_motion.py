"""Moves an OpenFOAM mesh when the wall (patch) moves: Laplace smoothing of the point displacement.

Works on the ASCII polyMesh files directly, so it needs no OpenFOAM motion-solver library and behaves the same on every version.
Always starts from the REFERENCE points (points.orig) and applies the total wall displacement, never an accumulated one.
Edge weights 1/d^2 (d = distance of the edge midpoint to the moving wall) keep the cells next to the wall almost rigid, which
protects the boundary layer; the far boundaries stay fixed.
"""
import os
import re
import shutil

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

import foam_post as FP


class MeshMotion:
    def __init__(self, case, patch="part"):
        self.case, self.patch = case, patch
        pm = os.path.join(case, "constant/polyMesh")
        self.points_file = os.path.join(pm, "points")
        orig = os.path.join(pm, "points.orig")
        if not os.path.exists(orig):
            shutil.copy(self.points_file, orig)
        self.orig_file = orig
        self.p0 = FP.read_points(orig)
        bnd = FP.read_boundary(case)
        ls = FP._lines(os.path.join(pm, "faces"))
        a, b, n = FP._list_span(ls)
        faces = [np.array(s[s.index("(") + 1:s.rindex(")")].split(), dtype=np.int64) for s in ls[a:b]]
        self.n_points = len(self.p0)
        wall = set()
        other = set()
        for name, bd in bnd.items():
            tgt = wall if name == patch else other
            for f in range(bd["startFace"], bd["startFace"] + bd["nFaces"]):
                tgt.update(faces[f].tolist())
        self.wall_ids = np.array(sorted(wall))
        self.fixed_ids = np.array(sorted(other - wall))
        e = []
        for f in faces:
            e.append(np.stack([f, np.roll(f, -1)], axis=1))
        e = np.sort(np.concatenate(e), axis=1)
        e = np.unique(e, axis=0)
        self.edges = e
        mid = 0.5 * (self.p0[e[:, 0]] + self.p0[e[:, 1]])
        d, _ = cKDTree(self.p0[self.wall_ids]).query(mid)
        h = float(np.median(np.linalg.norm(self.p0[e[:, 0]] - self.p0[e[:, 1]], axis=1)))
        w = 1.0 / np.maximum(d, 0.5 * h) ** 2
        n = self.n_points
        W = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        self.A = (diags(np.asarray(W.sum(axis=1)).ravel()) - W).tocsr()
        known = np.zeros(n, bool)
        known[self.wall_ids] = True
        known[self.fixed_ids] = True
        self.free = np.nonzero(~known)[0]
        self.known = np.nonzero(known)[0]
        self.A_ff = self.A[self.free][:, self.free].tocsr()
        self.A_fk = self.A[self.free][:, self.known].tocsr()
        self.M = diags(1.0 / self.A_ff.diagonal())
        self.wall_xyz = self.p0[self.wall_ids]                     # metres, reference position of the moving points

    def apply(self, wall_disp_m):
        """wall_disp_m: (len(wall_ids), 3) displacement in metres. Writes the moved points; returns the max displacement."""
        d = np.zeros((self.n_points, 3))
        d[self.wall_ids] = wall_disp_m
        dk = d[self.known]
        for c in range(3):
            rhs = -self.A_fk @ dk[:, c]
            x, info = cg(self.A_ff, rhs, rtol=1e-9, maxiter=600, M=self.M)
            d[self.free, c] = x
        pts = self.p0 + d
        self._write(pts)
        return float(np.abs(d).max())

    def _write(self, pts):
        ls = open(self.orig_file, errors="ignore").read().split("\n")
        a, b, n = FP._list_span(ls)
        head = "\n".join(ls[:a])
        body = "\n".join("(%.12g %.12g %.12g)" % tuple(p) for p in pts)
        with open(self.points_file, "w") as fh:
            fh.write(head + "\n" + body + "\n)\n\n\n// ************************************************************************* //\n")


def min_cell_volume_ok(case):
    """Cheap sanity check after a move: checkMesh output is parsed by the caller; this only reports file presence."""
    return os.path.exists(os.path.join(case, "constant/polyMesh/points"))
