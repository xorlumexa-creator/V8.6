"""The contract every solver adapter fulfils.

A Participant owns one solver and a few interface meshes (point clouds, mm or whatever unit the coupling agrees on).  Per coupling step
the driver calls advance(dt, inputs) with the data this participant READS and expects the data it WRITES back.  For implicit coupling the
driver also needs save_state()/restore_state() so an iteration can be repeated (a stateless solver returns None).

    info() -> {"meshes": {name: (n,3) points}, "read": {data: mesh}, "write": {data: mesh}, "dim": {data: 1|3}}
"""
import json
import os
import subprocess
import sys

import numpy as np


class Participant:
    name = "participant"

    def __init_subclass__(cls, **kw):
        """Remember the constructor arguments of every adapter, so it can be re-created in another process from plain JSON."""
        super().__init_subclass__(**kw)
        import functools
        import inspect
        init = cls.__dict__.get("__init__")
        if init is None:
            return

        @functools.wraps(init)
        def wrapped(self, *a, **k):
            if not hasattr(self, "_ctor_kwargs"):
                try:
                    b = inspect.signature(init).bind(self, *a, **k)
                    b.apply_defaults()
                    self._ctor_kwargs = {n: v for n, v in b.arguments.items() if n != "self"}
                except TypeError:
                    pass
            init(self, *a, **k)
        cls.__init__ = wrapped

    def info(self):
        raise NotImplementedError

    def initialize(self):
        pass

    def advance(self, dt, inputs):
        raise NotImplementedError

    def save_state(self):
        return None

    def restore_state(self, state):
        pass

    def finalize(self):
        pass

    # how to re-create this adapter in another process (preCICE engine): ("pkg.module:Class", {json kwargs}) or None
    def adapter_spec(self):
        kw = getattr(self, "_ctor_kwargs", None)
        if kw is None or type(self).__module__ == "__main__":
            return None
        try:
            json.dumps(kw)
        except TypeError:
            return None
        return (f"{type(self).__module__}:{type(self).__qualname__}", kw)


class CallableParticipant(Participant):
    """Wrap plain functions: fn(dt, inputs, state) -> (outputs, new_state).  Handy for tests and tiny analytic models."""

    def __init__(self, name, meshes, read, write, dim, fn, state0=None):
        self.name, self._info, self._fn, self.state = name, {"meshes": meshes, "read": read, "write": write, "dim": dim}, fn, state0

    def info(self):
        return self._info

    def advance(self, dt, inputs):
        out, self.state = self._fn(dt, inputs, self.state)
        return out

    def save_state(self):
        import copy
        return copy.deepcopy(self.state)

    def restore_state(self, s):
        import copy
        self.state = copy.deepcopy(s)


def _enc(d):
    return {k: np.asarray(v, float).tolist() for k, v in d.items()}


def _dec(d):
    return {k: np.asarray(v, float) for k, v in d.items()}


class RemoteParticipant(Participant):
    """Runs an adapter class in a worker process (any Python that can import it, e.g. the conda env that holds pychrono/pyprecice).
    Protocol: one JSON object per line on the worker's stdin/stdout; everything else the solver prints goes to the log file."""

    def __init__(self, name, adapter, kwargs=None, python=None, pythonpath=None, log_path=None, timeout=600.0):
        self.name, self.adapter, self.kwargs, self.timeout = name, adapter, dict(kwargs or {}), float(timeout)
        self.python = python or sys.executable
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))                 # .../src
        self.pythonpath = os.pathsep.join([p for p in ([here] + list(pythonpath or [])) if p])
        self.log_path = log_path or os.devnull
        self._p, self._info = None, None
        self._start()

    def _start(self):
        env = dict(os.environ, PYTHONPATH=self.pythonpath + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONUNBUFFERED="1")
        self._log = open(self.log_path, "ab")
        self._p = subprocess.Popen([self.python, "-m", "coupling.worker", self.adapter, json.dumps(self.kwargs)], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=self._log, env=env, text=True, bufsize=1, cwd=self.pythonpath.split(os.pathsep)[0])
        self._info = self._call({"op": "info"})["info"]

    def _call(self, msg):
        import select
        if self._p.poll() is not None:
            raise RuntimeError(f"worker for {self.name} has exited (code {self._p.returncode}); see {self.log_path}")
        self._p.stdin.write(json.dumps(msg) + "\n")
        self._p.stdin.flush()
        while True:
            r, _, _ = select.select([self._p.stdout], [], [], self.timeout)
            if not r:
                self._p.kill()
                raise RuntimeError(f"worker for {self.name} did not answer within {self.timeout:.0f} s")
            line = self._p.stdout.readline()
            if not line:
                raise RuntimeError(f"worker for {self.name} closed its pipe (code {self._p.poll()}); see {self.log_path}")
            if line.startswith("@@"):
                out = json.loads(line[2:])
                if "error" in out:
                    raise RuntimeError(f"{self.name}: {out['error']}")
                return out

    def info(self):
        i = self._info
        return {"meshes": {k: np.asarray(v, float) for k, v in i["meshes"].items()}, "read": i["read"], "write": i["write"], "dim": i["dim"]}

    def initialize(self):
        self._call({"op": "initialize"})

    def advance(self, dt, inputs):
        return _dec(self._call({"op": "advance", "dt": dt, "inputs": _enc(inputs)})["outputs"])

    def save_state(self):
        return self._call({"op": "save_state"})["token"]

    def restore_state(self, token):
        self._call({"op": "restore_state", "token": token})

    def finalize(self):
        try:
            if self._p and self._p.poll() is None:
                self._call({"op": "finalize"})
                self._p.stdin.close()
                self._p.wait(timeout=20)
        except Exception:
            if self._p and self._p.poll() is None:
                self._p.kill()
        finally:
            try:
                self._log.close()
            except Exception:
                pass

    def adapter_spec(self):
        return (self.adapter, self.kwargs)
