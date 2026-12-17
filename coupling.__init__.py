"""Lumexa coupling layer: one way to connect every solver (Code_Aster, OpenFOAM, SU2, Elmer, PyChrono, ...) the way preCICE does.

    participant.py   what a solver adapter must provide (Participant) + RemoteParticipant (adapter in another Python, e.g. the conda env)
    mapping.py       data mapping between non-matching interface meshes: nearest, idw, rbf (thin-plate splines); consistent / conservative
    accel.py         fixed-point acceleration: constant relaxation, Aitken, IQN-ILS (the same family preCICE offers)
    driver.py        Coupling: serial/parallel explicit and serial implicit schemes over time windows, convergence measures
    precice_engine.py  the SAME coupling run through real preCICE (config XML generated from the Coupling), for cross-checks and big cases
    adapters/        Code_Aster service, CFD-surface (OpenFOAM/SU2 loads), PyChrono (multibody), Elmer FEM (experimental, self-test gated)
    benchmarks.py    known-answer coupled problems that gate every adapter and engine

Importing this package needs numpy only; scipy / pychrono / pyprecice are imported where they are used, so an adapter can run in a
different interpreter (see RemoteParticipant).
"""
from .participant import Participant, CallableParticipant, RemoteParticipant          # noqa: F401
from .driver import Link, Coupling, CouplingError                                    # noqa: F401
from .mapping import Mapping                                                         # noqa: F401
from .accel import make_acceleration                                                 # noqa: F401
