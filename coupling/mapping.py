"""Data mapping between two point clouds (interface meshes).

consistent   intensive data (displacement, temperature, pressure): the field is interpolated; constants and linear fields stay exact.
conservative extensive data (force, heat flow): the transpose of the consistent map from the *target* mesh back to the *source* mesh,
             so the SUM over the interface is preserved exactly (rows of the consistent map sum to 1).
methods      "nearest" | "idw" (k nearest, inverse-distance, sparse) | "rbf" (global thin-plate splines + linear polynomial; dense,
             used up to RBF_MAX_POINTS points, otherwise it falls back to "idw" and says so in Mapping.info).
"""
import os

import numpy as np

RBF_MAX_POINTS = int(os.environ.get("COUPLING_RBF_MAX_POINTS", "2500"))


def _tps(r):
    out = np.zeros_like(r)
    m = r > 1e-300
    out[m] = r[m] ** 2 * np.log(r[m])
    return out


class _Interp:
    """Consistent interpolation from points P (n,3) to points Q (m,3).  apply(values (n,d)) -> (m,d);  apply_T(values (m,d)) -> (n,d) = M^T v."""

    def __init__(self, P, Q, method):
        from scipy.spatial import cKDTree
        self.P, self.Q, self.n, self.m = P, Q, len(P), len(Q)
        self.method = method
        if method == "rbf":
            self._build_rbf()
        else:
            from scipy.sparse import coo_matrix
            k = 1 if method == "nearest" else min(4, self.n)
            d, idx = cKDTree(P).query(Q, k=k)
            d, idx = np.asarray(d).reshape(self.m, k), np.asarray(idx).reshape(self.m, k)
            if method == "nearest":
                w = np.ones_like(d)
            else:
                w = 1.0 / np.maximum(d, 1e-12) ** 2
                hit = d[:, 0] < 1e-12
                w[hit] = 0.0
                w[hit, 0] = 1.0                                   # a coincident point is copied exactly
                w /= w.sum(axis=1, keepdims=True)
            rows = np.repeat(np.arange(self.m), k)
            self.M = coo_matrix((w.ravel(), (rows, idx.ravel())), shape=(self.m, self.n)).tocsr()

    def _build_rbf(self):
        from scipy.linalg import lu_factor
        from scipy.spatial.distance import cdist
        P, Q, n = self.P, self.Q, self.n
        c = P.mean(axis=0)
        _, s, vt = np.linalg.svd(P - c, full_matrices=False)
        keep = s > 1e-9 * max(s[0], 1e-30) if s[0] > 0 else np.zeros(3, bool)
        axes = vt[keep]                                           # principal axes that actually span the points (drops the normal of a flat patch)
        poly = lambda X: np.hstack([np.ones((len(X), 1)), (X - c) @ axes.T])
        Pp, self._Qp = poly(P), poly(Q)
        q = Pp.shape[1]
        S = np.zeros((n + q, n + q))
        S[:n, :n] = _tps(cdist(P, P))
        S[:n, n:], S[n:, :n] = Pp, Pp.T
        self._lu = lu_factor(S)
        self._Phi = _tps(cdist(Q, P))
        self.q = q

    def apply(self, v):
        if self.method != "rbf":
            return self.M @ v
        from scipy.linalg import lu_solve
        rhs = np.vstack([v, np.zeros((self.q, v.shape[1]))])
        coef = lu_solve(self._lu, rhs)
        return self._Phi @ coef[:self.n] + self._Qp @ coef[self.n:]

    def apply_T(self, v):
        if self.method != "rbf":
            return self.M.T @ v
        from scipy.linalg import lu_solve
        t = np.vstack([self._Phi.T @ v, self._Qp.T @ v])
        return lu_solve(self._lu, t)[:self.n]                     # S is symmetric


class Mapping:
    """Mapping(src_points, dst_points, kind, method).  apply(values on src) -> values on dst."""

    def __init__(self, src_points, dst_points, kind="consistent", method="rbf"):
        src, dst = np.asarray(src_points, float).reshape(-1, 3), np.asarray(dst_points, float).reshape(-1, 3)
        if kind not in ("consistent", "conservative") or method not in ("nearest", "idw", "rbf"):
            raise ValueError(f"mapping kind {kind!r} / method {method!r} not supported")
        if len(src) == 0 or len(dst) == 0:
            raise ValueError("an interface mesh has no vertices")
        self.kind, self.n_src, self.n_dst = kind, len(src), len(dst)
        used = method
        if method == "rbf" and max(len(src), len(dst)) > RBF_MAX_POINTS:
            used = "idw"
        self.method, self.info = used, ({"fallback": f"rbf -> idw ({max(len(src), len(dst))} points > {RBF_MAX_POINTS})"} if used != method else {})
        # consistent: interpolate src -> dst.  conservative: transpose of the consistent map dst -> src
        self._it = _Interp(src, dst, used) if kind == "consistent" else _Interp(dst, src, used)

    def apply(self, values):
        v = np.asarray(values, float)
        one_d = v.ndim == 1
        v = v.reshape(self.n_src, -1)
        out = self._it.apply(v) if self.kind == "consistent" else self._it.apply_T(v)
        return out.ravel() if one_d else out
