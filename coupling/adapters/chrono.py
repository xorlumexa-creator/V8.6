"""PyChrono rigid body (translation only) as a coupling participant.

reads   Force     (1 vertex, N)   applied at the centre of mass for the next step
writes  Position  (1 vertex)      centre of mass
        Velocity  (1 vertex)
The body is free (gravity set explicitly, default zero); attach constraints/joints by subclassing and overriding build().
Needs pychrono (conda-forge / projectchrono channel): run it through RemoteParticipant with the conda env's python.
"""
import numpy as np

from ..participant import Participant


class ChronoBody(Participant):
    name = "Chrono"

    def __init__(self, mass=1.0, x0=(0.0, 0.0, 0.0), v0=(0.0, 0.0, 0.0), gravity=(0.0, 0.0, 0.0), substeps=1, name="Chrono"):
        import pychrono as chrono
        self.chrono, self.name = chrono, name
        self.mass, self.x0, self.v0, self.g, self.substeps = float(mass), np.asarray(x0, float), np.asarray(v0, float), tuple(gravity), max(1, int(substeps))
        self.build()

    def build(self):
        c = self.chrono
        self.sys = c.ChSystemNSC()
        self.sys.SetGravitationalAcceleration(c.ChVector3d(*self.g))
        self.sys.SetTimestepperType(c.ChTimestepper.Type_EULER_IMPLICIT_LINEARIZED)
        b = c.ChBody()
        b.SetMass(self.mass)
        b.SetInertiaXX(c.ChVector3d(self.mass, self.mass, self.mass))
        b.SetPos(c.ChVector3d(*self.x0))
        b.SetPosDt(c.ChVector3d(*self.v0))
        self.sys.AddBody(b)
        self.body, self.acc = b, b.AddAccumulator()

    def info(self):
        return {"meshes": {"Body": np.zeros((1, 3))}, "read": {"Force": "Body"}, "write": {"Position": "Body", "Velocity": "Body"}, "dim": {"Force": 3, "Position": 3, "Velocity": 3}}

    def _read(self):
        p, v = self.body.GetPos(), self.body.GetPosDt()
        return {"Position": np.array([[p.x, p.y, p.z]]), "Velocity": np.array([[v.x, v.y, v.z]])}

    def advance(self, dt, inputs):
        c = self.chrono
        f = np.asarray(inputs.get("Force", np.zeros((1, 3))), float).reshape(3)
        h = dt / self.substeps
        for _ in range(self.substeps):
            self.body.EmptyAccumulator(self.acc)
            self.body.AccumulateForce(self.acc, c.ChVector3d(*f), self.body.GetPos(), False)
            self.sys.DoStepDynamics(h)
        return self._read()

    def save_state(self):
        p, v = self.body.GetPos(), self.body.GetPosDt()
        return (self.sys.GetChTime(), (p.x, p.y, p.z), (v.x, v.y, v.z))

    def restore_state(self, s):
        c = self.chrono
        self.sys.SetChTime(s[0])
        self.body.SetPos(c.ChVector3d(*s[1]))
        self.body.SetPosDt(c.ChVector3d(*s[2]))
