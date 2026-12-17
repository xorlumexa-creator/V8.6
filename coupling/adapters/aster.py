"""Code_Aster (through the analysis service, linear static) as a coupling participant.

reads   Force         (N, nodal, on the interface mesh)   -> applied as nodal forces on the solid surface
writes  Displacement  (mm, on the same vertices)
The interface mesh is `xyz_mm` (surface points of the part); if it is not given, one baseline solve returns the surface nodes.
Stateless (linear static) - restore_state is a no-op.  `last` keeps the latest result (von Mises, hotspot, mesh info) for reporting.
"""
import json
import urllib.error
import urllib.request
import uuid

import numpy as np

from ..participant import Participant


def post_solve(url, key, step_path, case, timeout):
    b = uuid.uuid4().hex
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="case_file"; filename="case.json"\r\nContent-Type: application/json\r\n\r\n'.encode(), json.dumps(case).encode(), b"\r\n",
             f'--{b}\r\nContent-Disposition: form-data; name="step"; filename="part.step"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode(),
             open(step_path, "rb").read(), f"\r\n--{b}--\r\n".encode()]
    req = urllib.request.Request(url.rstrip("/") + "/solve", data=b"".join(parts), headers={"Content-Type": f"multipart/form-data; boundary={b}", "X-API-KEY": key or ""})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"solver service HTTP {e.code}: {e.read().decode(errors='ignore')[:300]}")


class AsterSolid(Participant):
    def __init__(self, step_path, base_case, solver_url="http://127.0.0.1:8000", api_key="", xyz_mm=None, interface=None, timeout_s=300.0, name="Aster"):
        """interface: optional {"axis": 2, "value": 10.0, "tol": 1e-6} - keep only baseline surface nodes on that plane (used when xyz_mm is None)."""
        self.step_path, self.base_case, self.url, self.key, self.timeout = step_path, dict(base_case), solver_url, api_key, float(timeout_s)
        self.name, self.last, self._xyz, self._iface = name, None, None if xyz_mm is None else np.asarray(xyz_mm, float).reshape(-1, 3), interface

    def _solve(self, extra):
        case = dict(self.base_case, return_field=True, **extra)
        r = post_solve(self.url, self.key, self.step_path, case, self.timeout)
        if not r.get("ok"):
            raise RuntimeError(f"Code_Aster service [{r.get('stage')}]: {r.get('reason')}")
        return r["result"]

    def _discover(self):
        res = self._solve({})
        xyz = np.asarray(res["field"]["xyz_mm"], float)
        if self._iface:
            ax, val, tol = int(self._iface["axis"]), float(self._iface["value"]), float(self._iface.get("tol", 1e-6))
            xyz = xyz[np.abs(xyz[:, ax] - val) <= tol]
        if len(xyz) == 0:
            raise RuntimeError("no interface nodes found on the solid surface")
        self._xyz = xyz

    def info(self):
        if self._xyz is None:
            self._discover()
        return {"meshes": {"Surface": self._xyz}, "read": {"Force": "Surface"}, "write": {"Displacement": "Surface"}, "dim": {"Force": 3, "Displacement": 3}}

    def advance(self, dt, inputs):
        from scipy.spatial import cKDTree
        F = np.asarray(inputs["Force"], float).reshape(-1, 3)
        res = self._solve({"nodal_forces": {"xyz_mm": self._xyz.tolist(), "f_n": F.tolist()}})
        fx, fd = np.asarray(res["field"]["xyz_mm"], float), np.asarray(res["field"]["disp_mm"], float)
        _, nn = cKDTree(fx).query(self._xyz)
        self.last = {k: v for k, v in res.items() if k != "field"}
        return {"Displacement": fd[nn]}
