"""LOGE scalar fields (signed distance style: negative inside). All functions are vectorised over points P (n,3).

Branches are blended with a soft-min (log-sum-exp): symmetric, associative, and it can be updated incrementally (add / remove one
branch's contribution) which is what makes local regeneration possible without storing a field per branch.
"""
import math

import numpy as np

CLIP = 40.0


def round_cone(P, a, b, ra, rb):
    """Exact signed distance to a round cone (two spheres of radius ra at a and rb at b joined by a cone). Inigo Quilez' sdRoundCone."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a
    l2 = float(ba @ ba)
    rr = ra - rb
    if l2 < 1e-12 or abs(rr) >= math.sqrt(l2) * 0.999:                       # degenerate: one sphere contains the other
        big_c, big_r = (a, ra) if ra >= rb else (b, rb)
        return np.linalg.norm(P - big_c, axis=1) - big_r
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pa = P - a
    y = pa @ ba
    z = y - l2
    w = pa * l2 - np.outer(y, ba)
    x2 = np.einsum("ij,ij->i", w, w)
    y2, z2 = y * y * l2, z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d_top = np.sqrt(x2 + z2) * il2 - rb
    d_bot = np.sqrt(x2 + y2) * il2 - ra
    d_mid = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - ra
    return np.where(np.sign(z) * a2 * z2 > k, d_top, np.where(np.sign(y) * a2 * y2 < k, d_bot, d_mid)).astype(np.float32)


def sphere(P, c, r):
    return (np.linalg.norm(P - np.asarray(c, float), axis=1) - r).astype(np.float32)


def cylinder(P, c, axis, r, half_len):
    """Finite cylinder (flat ends), centre c, unit axis."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    q = P - np.asarray(c, float)
    h = q @ axis
    rad = np.linalg.norm(q - np.outer(h, axis), axis=1)
    dx, dy = rad - r, np.abs(h) - half_len
    return (np.minimum(np.maximum(dx, dy), 0) + np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))).astype(np.float32)


def soft_term(d, k):
    """One branch's contribution to the soft-min accumulator."""
    return np.exp(-np.clip(d / k, -CLIP, CLIP)).astype(np.float32)


def soft_value(acc, k):
    return (-k * np.log(np.maximum(acc, 1e-30))).astype(np.float32)


# ------------------------------------------------------------------------------------------------ shells, offsets
def shell(d, t):
    """Hollow the body: a skin of thickness t on the inside of the surface d=0."""
    return np.maximum(d, -(d + t))


# ------------------------------------------------------------------------------------------------ TPMS lattices
def _phase(P, cell):
    return 2.0 * np.pi * P / cell


def gyroid_value(P, cell):
    x = _phase(P, cell)
    return np.sin(x[:, 0]) * np.cos(x[:, 1]) + np.sin(x[:, 1]) * np.cos(x[:, 2]) + np.sin(x[:, 2]) * np.cos(x[:, 0])


def schwarz_p_value(P, cell):
    x = _phase(P, cell)
    return np.cos(x[:, 0]) + np.cos(x[:, 1]) + np.cos(x[:, 2])


def diamond_value(P, cell):
    x = _phase(P, cell)
    sx, sy, sz, cx, cy, cz = np.sin(x[:, 0]), np.sin(x[:, 1]), np.sin(x[:, 2]), np.cos(x[:, 0]), np.cos(x[:, 1]), np.cos(x[:, 2])
    return sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz


TPMS = {"gyroid": gyroid_value, "schwarz_p": schwarz_p_value, "diamond": diamond_value}
_GRAD = {"gyroid": np.float64(1.533), "schwarz_p": np.float64(1.313), "diamond": np.float64(1.489)}               # typical |grad f| / (2 pi / cell): turns f into an approximate distance


def grade(P, spec, default):
    """Spatially varying scalar. spec: number | {"axis":[x,y,z], "from":v0, "to":v1, "start":a, "end":b} (linear ramp along an axis) |
    {"center":[x,y,z], "r0":..., "r1":..., "start":a, "end":b} (ramp with distance from a point)."""
    if spec is None:
        return np.full(len(P), default, np.float32)
    if isinstance(spec, (int, float)):
        return np.full(len(P), float(spec), np.float32)
    if "axis" in spec:
        ax = np.asarray(spec["axis"], float)
        s = (P @ (ax / np.linalg.norm(ax)) - spec["from"]) / max(spec["to"] - spec["from"], 1e-9)
    else:
        s = (np.linalg.norm(P - np.asarray(spec["center"], float), axis=1) - spec["r0"]) / max(spec["r1"] - spec["r0"], 1e-9)
    s = np.clip(s, 0.0, 1.0)
    return (spec["start"] + (spec["end"] - spec["start"]) * s).astype(np.float32)


def tpms_sheet(P, kind, cell_spec, thickness_spec, default_cell=6.0, default_t=0.8):
    """Sheet-type TPMS: a wall of (graded) thickness around the minimal surface. cell and thickness may vary in space (graded lattice)."""
    cell = grade(P, cell_spec, default_cell)
    t = grade(P, thickness_spec, default_t)
    val = TPMS[kind](P, cell[:, None])
    scale = cell / (2.0 * np.pi * _GRAD[kind])
    return (np.abs(val) * scale - 0.5 * t).astype(np.float32)
