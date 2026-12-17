"""Known-answer coupled problems.  They gate every engine and adapter: a coupling that does not reproduce these is not trusted.

heat_strips     Dirichlet-Neumann steady conduction between two rods with NON-MATCHING interface meshes; the interface temperature has a
                closed form.  The plain fixed point diverges by construction (contraction factor -3); IQN-ILS converges.
added_mass      u = p/k on the solid, p = p0 - a u on the 'fluid' with a/k = 3 (the classic added-mass instability): u* = p0/(k+a).
chrono_oscillator  PyChrono mass + python spring-damper, explicitly coupled every dt, against the closed-form damped oscillator.
"""
import numpy as np

from .participant import Participant


def _line(n, H=1.0):
    y = np.linspace(0.0, H, n)
    return np.stack([np.zeros(n), y, np.zeros(n)], axis=1)


class HeatStrip(Participant):
    """One side of the strip model: every interface vertex is an independent 1-D rod (steady, linear profile).
    side='dirichlet' (left): reads Temperature, writes Flux (W/m2, intensive -> consistent mapping).  side='neumann' (right): reads Flux, writes Temperature."""

    def __init__(self, side, n, k, L, T_far0, T_far_amp, name=None):
        self.side, self.n, self.k, self.L = side, int(n), float(k), float(L)
        self.pts = _line(self.n)
        self.y = self.pts[:, 1]
        self.Tfar = float(T_far0) + float(T_far_amp) * np.sin(np.pi * self.y)
        self.name = name or ("Left" if side == "dirichlet" else "Right")

    def info(self):
        rd, wr = ({"Temperature": "I"}, {"Flux": "I"}) if self.side == "dirichlet" else ({"Flux": "I"}, {"Temperature": "I"})
        return {"meshes": {"I": self.pts}, "read": rd, "write": wr, "dim": {"Temperature": 1, "Flux": 1}}

    def advance(self, dt, inputs):
        if self.side == "dirichlet":
            Ti = np.asarray(inputs["Temperature"], float).reshape(-1)
            q = self.k * (self.Tfar - Ti) / self.L                  # flux into the right rod (+x), W/m2
            return {"Flux": q.reshape(-1, 1)}
        q = np.asarray(inputs["Flux"], float).reshape(-1)
        return {"Temperature": (self.Tfar + q * self.L / self.k).reshape(-1, 1)}


class Rod(Participant):
    """Intensive-only fixed point: solid u = p / k (consistent), fluid p = p0 - a u."""

    def __init__(self, side, n, k=1.0, a=3.0, p0=1.0, name=None):
        self.side, self.n, self.k, self.a, self.p0 = side, int(n), float(k), float(a), float(p0)
        self.pts = _line(self.n)
        self.name = name or ("Solid" if side == "solid" else "Fluid")

    def info(self):
        rd, wr = ({"Pressure": "I"}, {"Displacement": "I"}) if self.side == "solid" else ({"Displacement": "I"}, {"Pressure": "I"})
        return {"meshes": {"I": self.pts}, "read": rd, "write": wr, "dim": {"Pressure": 1, "Displacement": 1}}

    def advance(self, dt, inputs):
        if self.side == "solid":
            return {"Displacement": np.asarray(inputs["Pressure"], float).reshape(-1, 1) / self.k}
        u = np.asarray(inputs["Displacement"], float).reshape(-1, 1)
        return {"Pressure": self.p0 - self.a * u}


class SpringDamper(Participant):
    name = "Spring"

    def __init__(self, k, c):
        self.k, self.c = float(k), float(c)

    def info(self):
        return {"meshes": {"Body": np.zeros((1, 3))}, "read": {"Position": "Body", "Velocity": "Body"}, "write": {"Force": "Body"}, "dim": {"Force": 3, "Position": 3, "Velocity": 3}}

    def advance(self, dt, inputs):
        return {"Force": -self.k * np.asarray(inputs["Position"], float) - self.c * np.asarray(inputs["Velocity"], float)}


# ------------------------------------------------------------------------------------------------ the benchmarks
def heat_strips(engine="native", accel=None, n_left=17, n_right=23, max_iterations=40, mapping="rbf", python=None):
    from .driver import Coupling, Link
    kL, LL, kR, LR = 1.0, 1.0, 1.0, 3.0                                   # k1 L2 / (k2 L1) = 3  -> plain DN diverges
    Ta0, Ta1, Tb0, Tb1 = 100.0, 20.0, 0.0, 10.0
    left = HeatStrip("dirichlet", n_left, kL, LL, Ta0, Ta1)
    right = HeatStrip("neumann", n_right, kR, LR, Tb0, Tb1)
    ps = {"Left": left, "Right": right}
    links = [Link("Flux", "Left", "Right", kind="consistent", mapping=mapping), Link("Temperature", "Right", "Left", kind="consistent", mapping=mapping)]
    cpl = Coupling(ps, links, scheme="serial-implicit", first="Left", second="Right", acceleration=accel or {"type": "iqn-ils", "relaxation": 0.3},
                   max_iterations=max_iterations, convergence=[{"data": "Temperature", "rel": 1e-9}, {"data": "Flux", "rel": 1e-9}])
    res = cpl.run(1, 1.0, engine=engine, **({"python": python} if engine == "precice" else {}))
    Ti = res["outputs"]["Right"]["Temperature"].ravel()                      # on the right mesh
    gl, gr = kL / LL, kR / LR
    Ta_r = Ta0 + Ta1 * np.sin(np.pi * right.y)                              # left far-field sampled on the right mesh (smooth analytic)
    exact = (gl * Ta_r + gr * right.Tfar) / (gl + gr)
    err = float(np.abs(Ti - exact).max() / (Ta0 + Ta1 - Tb0))
    return {"name": "heat_strips (non-matching meshes, DN, contraction factor -3)", "ok": bool(res["converged"] and err < 0.01),
            "converged": res["converged"], "iterations": res["windows"][0]["iterations"], "max_error_over_range": err,
            "engine": res["engine"], "acceleration": accel or "iqn-ils"}


def added_mass(accel=None, n_solid=13, n_fluid=29, max_iterations=60, engine="native", python=None):
    from .driver import Coupling, Link
    solid, fluid = Rod("solid", n_solid), Rod("fluid", n_fluid)
    cpl = Coupling({"Fluid": fluid, "Solid": solid}, [Link("Pressure", "Fluid", "Solid"), Link("Displacement", "Solid", "Fluid")], first="Fluid", second="Solid",
                   acceleration=accel or {"type": "iqn-ils", "relaxation": 0.1}, max_iterations=max_iterations, convergence=[{"data": "Displacement", "rel": 1e-9}])
    res = cpl.run(1, 1.0, engine=engine, **({"python": python} if engine == "precice" else {}))
    u = res["outputs"]["Solid"]["Displacement"].ravel()
    exact = 1.0 / (1.0 + 3.0)
    err = float(np.abs(u - exact).max() / exact)
    return {"name": "added_mass (a/k = 3)", "ok": bool(res["converged"] and err < 1e-6), "converged": res["converged"], "iterations": res["windows"][0]["iterations"],
            "relative_error": err, "acceleration": accel or "iqn-ils"}


def chrono_oscillator(python=None, dt=5e-4, t_end=2.0, m=1.0, k=40.0, c=0.8, x0=0.1, engine="native"):
    """Explicit serial coupling Chrono (mass) <-> python spring-damper, vs x(t) = e^{-zeta w t}(x0 cos wd t + zeta w x0 / wd sin wd t)."""
    from .driver import Coupling, Link
    from .participant import RemoteParticipant
    chrono = RemoteParticipant("Chrono", "coupling.adapters.chrono:ChronoBody", {"mass": m, "x0": [x0, 0, 0], "substeps": 1}, python=python)
    try:
        cpl = Coupling({"Chrono": chrono, "Spring": SpringDamper(k, c)}, [Link("Force", "Spring", "Chrono", mapping="nearest"), Link("Position", "Chrono", "Spring", mapping="nearest"),
                                                                           Link("Velocity", "Chrono", "Spring", mapping="nearest")], scheme="serial-explicit", first="Spring", second="Chrono")
        n = int(round(t_end / dt))
        res = cpl.run(n, dt)
        x = float(res["outputs"]["Chrono"]["Position"][0, 0])
    finally:
        chrono.finalize()
    w0 = np.sqrt(k / m)
    zeta = c / (2 * np.sqrt(k * m))
    wd = w0 * np.sqrt(1 - zeta ** 2)
    exact = np.exp(-zeta * w0 * t_end) * (x0 * np.cos(wd * t_end) + zeta * w0 * x0 / wd * np.sin(wd * t_end))
    err = abs(x - exact) / x0
    return {"name": "chrono_oscillator (explicit staggered coupling)", "ok": bool(err < 0.02), "x_t_end": x, "exact": float(exact), "error_over_amplitude": float(err), "windows": n, "dt": dt, "engine": "native"}


def force_mapping(n_fluid=400, n_solid=45, method="rbf", seed=3):
    """Fluid (fine, scattered) -> solid (coarse, scattered) on a curved patch.  A conservative map must keep the total force AND the
    first moment (hence the torque about any point) exactly, because the linear polynomial of the RBF system is reproduced; a consistent
    map must reproduce a linear field exactly."""
    from .mapping import Mapping
    rng = np.random.default_rng(seed)
    uv = lambda n: rng.random((n, 2))
    surf = lambda a: np.stack([a[:, 0] * 40.0, a[:, 1] * 20.0, 2.0 * np.sin(a[:, 0] * 3.0)], axis=1)       # mm, gently curved
    pf, ps = surf(uv(n_fluid)), surf(uv(n_solid))
    F = np.stack([0.01 * np.sin(pf[:, 0] / 9.0), 0.02 * np.cos(pf[:, 1] / 7.0), 0.1 + 0.001 * pf[:, 0]], axis=1)         # N per fluid face
    G = Mapping(pf, ps, "conservative", method).apply(F)
    dsum = float(np.abs(G.sum(axis=0) - F.sum(axis=0)).max())
    dmom = float(np.abs(np.cross(ps, G).sum(axis=0) - np.cross(pf, F).sum(axis=0)).max())
    lin = lambda X: np.stack([1 + 2 * X[:, 0] - X[:, 1], X[:, 2] * 0.5 + X[:, 0], 3 - X[:, 1] * 0.25], axis=1)
    lerr = float(np.abs(Mapping(ps, pf, "consistent", method).apply(lin(ps)) - lin(pf)).max())
    ok = dsum < 1e-9 and (method != "rbf" or (dmom < 1e-6 and lerr < 1e-6)) and (method == "rbf" or dsum < 1e-9)
    return {"name": f"force_mapping ({method}): conservative sum/moment, consistent linear field", "ok": bool(ok), "force_sum_error_n": dsum, "moment_error_nmm": dmom,
            "linear_field_error": lerr}


# ------------------------------------------------------------------------------------------------ real Code_Aster through the coupler
class WinklerFluid(Participant):
    """Python 'fluid' that loads the top face with a pressure and answers with a foundation reaction: F_i = (p_load - a u_z,i) A_i  (Winkler bed)."""

    def __init__(self, xyz, area, p_load, a, name="Bed"):
        self.xyz, self.A, self.p, self.a, self.name = np.asarray(xyz, float).reshape(-1, 3), np.asarray(area, float).reshape(-1), float(p_load), float(a), name

    def info(self):
        return {"meshes": {"Top": self.xyz}, "read": {"Displacement": "Top"}, "write": {"Force": "Top"}, "dim": {"Force": 3, "Displacement": 3}}

    def advance(self, dt, inputs):
        u = np.asarray(inputs["Displacement"], float).reshape(-1, 3)
        F = np.zeros_like(u)
        F[:, 2] = (self.p - self.a * u[:, 2]) * self.A
        return {"Force": F}


def _tributary_areas(xy):
    from scipy.spatial import Delaunay
    tri = Delaunay(xy)
    a = np.zeros(len(xy))
    for s in tri.simplices:
        p = xy[s]
        ar = 0.5 * abs((p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1]))
        a[s] += ar / 3.0
    return a


def beam_on_foundation_tip(E, I, L, k_line, q_line, n=200):
    """Cantilever Euler-Bernoulli beam on a Winkler foundation (Hermite FEM): tip deflection for E I w'''' + k w = q."""
    h = L / n
    nd = 2 * (n + 1)
    K = np.zeros((nd, nd))
    f = np.zeros(nd)
    kb = E * I / h ** 3 * np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h], [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]])
    kf = k_line * h / 420.0 * np.array([[156, 22 * h, 54, -13 * h], [22 * h, 4 * h * h, 13 * h, -3 * h * h], [54, 13 * h, 156, -22 * h], [-13 * h, -3 * h * h, -22 * h, 4 * h * h]])
    fe = q_line * h / 12.0 * np.array([6, h, 6, -h])
    for e in range(n):
        idx = slice(2 * e, 2 * e + 4)
        K[idx, idx] += kb + kf
        f[idx] += fe
    free = np.arange(2, nd)                                   # clamp node 0 (w = theta = 0)
    w = np.zeros(nd)
    w[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    return float(w[-2])


def _box_step(path, dx, dy, dz):
    try:
        import gmsh
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("box")
        gmsh.model.occ.addBox(0, 0, 0, dx, dy, dz)
        gmsh.model.occ.synchronize()
        gmsh.write(path)
        gmsh.finalize()
    except ImportError:
        from build123d import Box, export_step, Pos
        export_step(Pos(dx / 2, dy / 2, dz / 2) * Box(dx, dy, dz), path)


def aster_winkler(solver_url="http://127.0.0.1:8000", api_key="", engine="native", python=None, accel=None, max_iterations=40, workdir=None):
    """Cantilever 100 x 20 x 10 mm (aluminium) solved by the real Code_Aster service, loaded on its top face by a Winkler 'fluid'.
    The partitioned solution must match the Euler-Bernoulli beam on an elastic foundation (3-D vs beam theory: a few %), and the
    plain fixed point (no acceleration) diverges because the bed is stiff compared with the beam (beta L = 1.5)."""
    import os
    import tempfile
    from .adapters.aster import AsterSolid
    from .driver import Coupling, Link
    work = workdir or tempfile.mkdtemp(prefix="cpl_aster_")
    step = os.path.join(work, "box.step")
    L, b, h, E, nu = 100.0, 20.0, 10.0, 70000.0, 0.33
    _box_step(step, L, b, h)
    base = {"material": {"E_mpa": E, "nu": nu}, "bbox_mm": {"min": [0, 0, 0], "max": [L, b, h]},
            "faces": {"fixed": [{"center": [0, b / 2, h / 2], "area": b * h, "bbox_min": [0, 0, 0], "bbox_max": [0, b, h]}], "loads": []}, "min_thickness_mm": h}
    solid = AsterSolid(step, base, solver_url=solver_url, api_key=api_key, interface={"axis": 2, "value": h, "tol": 1e-3})
    xyz = solid.info()["meshes"]["Surface"]
    I = b * h ** 3 / 12.0
    k_line = 5.0625 * 4.0 * E * I / L ** 4                    # beta L = 1.5
    a = k_line / b                                            # MPa/mm
    p_load = -0.01                                            # MPa, downward
    bed = WinklerFluid(xyz.tolist(), _tributary_areas(xyz[:, :2]).tolist(), p_load, a)
    cpl = Coupling({"Bed": bed, "Aster": solid}, [Link("Force", "Bed", "Aster", kind="conservative", mapping="nearest"), Link("Displacement", "Aster", "Bed", mapping="nearest")],
                   first="Bed", second="Aster", acceleration=accel or {"type": "iqn-ils", "relaxation": 0.05}, max_iterations=max_iterations, convergence=[{"data": "Displacement", "rel": 1e-6}])
    kw = {"python": python, "workdir": work} if engine == "precice" else {}
    res = cpl.run(1, 1.0, engine=engine, **kw)
    u = res["outputs"]["Aster"]["Displacement"]
    tip = float(u[xyz[:, 0] > L - 1e-3][:, 2].mean())
    ref = beam_on_foundation_tip(E, I, L, k_line, p_load * b)
    rel = abs(tip - ref) / abs(ref)
    return {"name": "aster_winkler (real Code_Aster + Winkler bed, beta L = 1.5)", "ok": bool(res["converged"] and rel < 0.08), "converged": res["converged"], "iterations": res["windows"][0]["iterations"],
            "tip_deflection_mm": tip, "beam_on_foundation_mm": ref, "relative_difference": rel, "interface_nodes": int(len(xyz)), "engine": res["engine"], "seconds": res["seconds"]}
