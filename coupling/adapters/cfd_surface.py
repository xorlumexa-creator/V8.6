"""A solved CFD surface (OpenFOAM or SU2 result from the CFD service) as a coupling participant: rigid-wall, one-way load source.

writes  Force  (N per wall face, on the face centres, same units as the solid mesh: mm)
Use it with serial-explicit coupling to a structural participant; for the two-way loop use fsi_precice (OpenFOAM) or a deformable CFD participant.
`surface` is the CFD service's encoded surface ({"columns": [...], "n": n, "dtype": "float32", "data_b64": ...}) or an (n, >=7) array.
"""
import base64

import numpy as np

from ..participant import Participant


def decode_surface(surface):
    if isinstance(surface, dict):
        a = np.frombuffer(base64.b64decode(surface["data_b64"]), dtype=surface.get("dtype", "float32")).reshape(int(surface["n"]), len(surface["columns"]))
        cols = {c: i for i, c in enumerate(surface["columns"])}
        return a.astype(float), cols
    a = np.asarray(surface, float)
    return a, {c: i for i, c in enumerate(["cx_mm", "cy_mm", "cz_mm", "area_mm2", "tx_mpa", "ty_mpa", "tz_mpa"])}


class CfdSurfaceLoad(Participant):
    def __init__(self, surface, scale=1.0, name="CFD"):
        a, c = decode_surface(surface)
        self.xyz = a[:, [c["cx_mm"], c["cy_mm"], c["cz_mm"]]]
        self.F = float(scale) * a[:, [c["tx_mpa"], c["ty_mpa"], c["tz_mpa"]]] * a[:, [c["area_mm2"]]]      # MPa x mm2 = N
        self.name = name

    def info(self):
        return {"meshes": {"Wall": self.xyz}, "read": {}, "write": {"Force": "Wall"}, "dim": {"Force": 3}}

    def advance(self, dt, inputs):
        return {"Force": self.F}
