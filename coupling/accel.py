"""Fixed-point acceleration for implicit coupling.  Iteration: given the input x_k of a coupling iteration and its output x~_k = H(x_k),
the residual is r_k = x~_k - x_k; an acceleration returns x_{k+1}.  All of them work on one flat vector (the accelerated data)."""
import numpy as np


class Constant:
    def __init__(self, relaxation=0.5, **_):
        self.omega = float(relaxation)

    def new_window(self):
        pass

    def step(self, x, xt):
        return x + self.omega * (xt - x)


class Aitken:
    """Dynamic scalar relaxation (Irons-Tuck)."""

    def __init__(self, relaxation=0.5, **_):
        self.omega0 = float(relaxation)
        self.new_window()

    def new_window(self):
        self.omega, self.r_prev = self.omega0, None

    def step(self, x, xt):
        r = xt - x
        if self.r_prev is not None:
            dr = r - self.r_prev
            den = float(dr @ dr)
            if den > 1e-300:
                self.omega = -self.omega * float(self.r_prev @ dr) / den
                self.omega = float(np.clip(self.omega, -2.0, 2.0)) if self.omega != 0 else self.omega0
        self.r_prev = r
        return x + self.omega * r


class IQNILS:
    """Interface quasi-Newton with inverse Jacobian from a least-squares model (Degroote et al.): x_{k+1} = x~_k + W c, V c ~ -r_k.
    max_used_iterations columns are kept, time_windows_reused earlier windows are re-used, columns that are (almost) linearly dependent are filtered (QR2)."""

    def __init__(self, relaxation=0.1, max_used_iterations=30, time_windows_reused=0, filter_limit=1e-2, **_):
        self.omega0, self.max_cols, self.reuse, self.eps = float(relaxation), int(max_used_iterations), int(time_windows_reused), float(filter_limit)
        self.past = []                                       # list of per-window (V, W) column lists, oldest first
        self.new_window(first=True)

    def new_window(self, first=False):
        if not first and self.V:
            self.past.append((self.V, self.W))
            self.past = self.past[-self.reuse:] if self.reuse > 0 else []
        self.V, self.W = [], []                              # newest first
        self.r_prev = self.xt_prev = None

    def _filtered(self):
        cols_v = [c for V, _ in reversed(self.past) for c in V] if self.past else []
        cols_w = [c for _, W in reversed(self.past) for c in W] if self.past else []
        Vs, Ws = list(self.V) + cols_v, list(self.W) + cols_w
        Vs, Ws = Vs[:self.max_cols], Ws[:self.max_cols]
        keep_v, keep_w, Q = [], [], []
        for v, w in zip(Vs, Ws):                                       # newest first: keep a column only if it adds a direction
            nv = np.linalg.norm(v)
            if nv < 1e-300:
                continue
            u = v.copy()
            for q in Q:
                u -= (q @ u) * q
            if np.linalg.norm(u) < self.eps * nv:
                continue
            Q.append(u / np.linalg.norm(u))
            keep_v.append(v)
            keep_w.append(w)
        return keep_v, keep_w

    def step(self, x, xt):
        r = xt - x
        if self.r_prev is not None:
            self.V.insert(0, r - self.r_prev)
            self.W.insert(0, xt - self.xt_prev)
        self.r_prev, self.xt_prev = r, xt
        Vs, Ws = self._filtered()
        if not Vs:
            return x + self.omega0 * r
        V, W = np.stack(Vs, axis=1), np.stack(Ws, axis=1)
        c, *_ = np.linalg.lstsq(V, -r, rcond=None)
        return xt + W @ c


def make_acceleration(spec):
    """spec: None | "none" | {"type": "constant"|"aitken"|"iqn-ils", ...kwargs}"""
    if not spec or spec == "none":
        return Constant(relaxation=1.0)
    s = dict(spec) if isinstance(spec, dict) else {"type": str(spec)}
    t = str(s.pop("type", "iqn-ils")).lower().replace("_", "-")
    if t in ("constant", "relaxation"):
        return Constant(**s)
    if t == "aitken":
        return Aitken(**s)
    if t in ("iqn-ils", "iqnils"):
        return IQNILS(**s)
    raise ValueError(f"unknown acceleration {t!r} (constant, aitken, iqn-ils)")
