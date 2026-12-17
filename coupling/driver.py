"""Partitioned coupling driver ("native engine"): the same ideas as preCICE, in Python.

    links      Link(data, frm, to): data written by `frm` is mapped onto the mesh `to` reads it on (consistent | conservative).
    schemes    serial-explicit | parallel-explicit | serial-implicit (first computes, second answers; iterate each time window to a fixed point)
    implicit   the data the SECOND participant writes towards the first is accelerated (relaxation / Aitken / IQN-ILS); convergence is
               measured on named data with a relative and/or absolute limit; every iteration restores the participants' saved states.

run() never raises for solver trouble that the caller can act on: it raises CouplingError with the participant and the reason.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from .accel import make_acceleration
from .mapping import Mapping


class CouplingError(RuntimeError):
    pass


@dataclass
class Link:
    data: str                    # name the sender writes
    frm: str
    to: str
    dst_data: str = None         # name the receiver reads (default: same)
    kind: str = "consistent"     # consistent | conservative
    mapping: str = "rbf"         # rbf | idw | nearest

    @property
    def rd(self):
        return self.dst_data or self.data


@dataclass
class Coupling:
    participants: dict                              # name -> Participant
    links: list
    scheme: str = "serial-implicit"
    first: str = None
    second: str = None
    acceleration: object = field(default_factory=lambda: {"type": "iqn-ils", "relaxation": 0.1})
    max_iterations: int = 50
    convergence: list = field(default_factory=list)  # [{"data": "Displacement", "rel": 1e-4, "abs": 0.0}]
    min_iterations: int = 1

    def __post_init__(self):
        if self.scheme not in ("serial-explicit", "parallel-explicit", "serial-implicit"):
            raise ValueError(f"scheme {self.scheme!r}: serial-explicit, parallel-explicit or serial-implicit")
        names = list(self.participants)
        if self.scheme.startswith("serial") or self.first:
            if len(names) != 2:
                raise ValueError("this driver couples exactly two participants per scheme; chain schemes for more (see run_chain)")
            self.first = self.first or names[0]
            self.second = self.second or [n for n in names if n != self.first][0]
        self.infos = {n: p.info() for n, p in self.participants.items()}
        self._maps = {}
        for ln in self.links:
            src, dst = self.infos[ln.frm], self.infos[ln.to]
            if ln.data not in src["write"] or ln.rd not in dst["read"]:
                raise ValueError(f"link {ln.data}: {ln.frm} must write '{ln.data}' and {ln.to} must read '{ln.rd}'")
            sp, dp = src["meshes"][src["write"][ln.data]], dst["meshes"][dst["read"][ln.rd]]
            self._maps[id(ln)] = Mapping(sp, dp, ln.kind, ln.mapping)

    # ------------------------------------------------------------------------------------------------ helpers
    def _zero_outputs(self, name):
        i = self.infos[name]
        return {d: np.zeros((len(i["meshes"][m]), int(i["dim"].get(d, 3)))) for d, m in i["write"].items()}

    def _route(self, outputs, receiver):
        """outputs: {participant: {data: array}} -> the inputs `receiver` reads, mapped onto its meshes."""
        ins = {}
        for ln in self.links:
            if ln.to == receiver:
                v = outputs[ln.frm][ln.data]
                ins[ln.rd] = self._maps[id(ln)].apply(v)
        return ins

    def _advance(self, name, dt, inputs):
        try:
            out = self.participants[name].advance(dt, inputs)
        except Exception as e:
            raise CouplingError(f"{name}: {type(e).__name__}: {e}") from e
        i = self.infos[name]
        for d, m in i["write"].items():
            if d not in out:
                raise CouplingError(f"{name} did not return '{d}'")
            out[d] = np.asarray(out[d], float).reshape(len(i["meshes"][m]), -1)
        return out

    def _sums(self, out_prev, ins):
        rep = []
        for ln in self.links:
            if ln.kind == "conservative":
                a, b = out_prev[ln.frm][ln.data], ins[ln.to][ln.rd]
                rep.append({"data": ln.data, "from": ln.frm, "to": ln.to, "sum_sent": np.asarray(a).sum(axis=0).tolist(), "sum_received": np.asarray(b).sum(axis=0).tolist()})
        return rep

    # ------------------------------------------------------------------------------------------------ run
    def run(self, n_windows=1, dt=1.0, on_iteration=None, engine="native", **engine_kw):
        """engine="native" (this module) or "precice" (real preCICE, see precice_engine.run_precice)."""
        if engine == "precice":
            from .precice_engine import run_precice
            return run_precice(self, n_windows, dt, **engine_kw)
        if engine != "native":
            raise ValueError("engine must be 'native' or 'precice'")
        t0 = time.time()
        for p in self.participants.values():
            p.initialize()
        out = {n: self._zero_outputs(n) for n in self.participants}
        windows, ok = [], True
        try:
            for w in range(int(n_windows)):
                rec = (self._implicit_window if self.scheme == "serial-implicit" else self._explicit_window)(w, dt, out, on_iteration)
                windows.append(rec)
                ok = ok and rec["converged"]
        finally:
            pass
        return {"ok": True, "converged": bool(ok), "engine": "native", "scheme": self.scheme, "windows": windows, "outputs": {n: {d: v.copy() for d, v in o.items()} for n, o in out.items()},
                "seconds": round(time.time() - t0, 3)}

    def close(self):
        for p in self.participants.values():
            try:
                p.finalize()
            except Exception:
                pass

    def _explicit_window(self, w, dt, out, cb):
        F, S = (self.first, self.second) if self.first else (None, None)
        if self.scheme == "serial-explicit":
            out[F] = self._advance(F, dt, self._route(out, F))
            out[S] = self._advance(S, dt, self._route(out, S))
        else:                                                           # parallel-explicit: everyone uses the previous window's data
            prev = {n: {d: v.copy() for d, v in o.items()} for n, o in out.items()}
            for n in self.participants:
                out[n] = self._advance(n, dt, self._route(prev, n))
        return {"window": w, "iterations": 1, "converged": True, "measures": []}

    def _implicit_window(self, w, dt, out, cb):
        F, S = self.first, self.second
        accel = make_acceleration(self.acceleration)
        accel.new_window()
        states = {n: p.save_state() for n, p in self.participants.items()}
        # data the second participant sends towards the first: that is what gets accelerated (as in preCICE)
        acc_keys = sorted({ln.data for ln in self.links if ln.frm == S and ln.to == F})
        if not acc_keys:
            raise ValueError("implicit coupling needs at least one link from the second participant back to the first")
        pack = lambda o: np.concatenate([o[S][k].ravel() for k in acc_keys])
        shapes = {k: out[S][k].shape for k in acc_keys}

        def unpack(vec):
            o, i = {n: dict(v) for n, v in out.items()}, 0
            for k in acc_keys:
                n = int(np.prod(shapes[k]))
                o[S][k] = vec[i:i + n].reshape(shapes[k])
                i += n
            return o

        x = pack(out)                                                   # initial guess: the last converged window (zeros in the first)
        prev_meas, hist, converged, k = {}, [], False, 0
        for k in range(1, self.max_iterations + 1):
            cur = unpack(x)
            out_F = self._advance(F, dt, self._route(cur, F))
            cur[F] = out_F
            in_S = self._route(cur, S)
            out_S = self._advance(S, dt, in_S)
            cur[S] = out_S
            xt = pack(cur)
            # convergence measures on the data as the receiver sees it
            meas, ok_all = {}, True
            for c in (self.convergence or [{"data": acc_keys[0], "rel": 1e-3}]):
                d = c["data"]
                vec = in_S[d] if d in in_S else out_S[d]
                prev = prev_meas.get(d)
                if prev is None:
                    r_rel = r_abs = float("inf")
                else:
                    diff = float(np.linalg.norm(vec - prev))
                    r_abs, r_rel = diff, diff / max(float(np.linalg.norm(vec)), 1e-300)
                prev_meas[d] = vec.copy()
                meas[d] = {"rel": r_rel, "abs": r_abs}
                good = (c.get("rel") is not None and r_rel < c["rel"]) or (c.get("abs") is not None and r_abs < c["abs"])
                ok_all = ok_all and good
            res = float(np.linalg.norm(xt - x))
            hist.append({"iteration": k, "residual": res, "measures": meas})
            if cb:
                cb(w, k, meas)
            if ok_all and k >= self.min_iterations:
                converged = True
                break
            if k == self.max_iterations:
                break
            x = accel.step(x, xt)
            for n, p in self.participants.items():
                p.restore_state(states[n])
        out.update({n: v for n, v in cur.items()})
        return {"window": w, "iterations": k, "converged": converged, "measures": hist, "links": self._sums(out, {S: in_S, F: self._route(cur, F)})}
