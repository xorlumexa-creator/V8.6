"""Builds an OpenFOAM case (ESI flavour, v1912 or newer) for steady, incompressible external flow around one part.

Pure Python, no OpenFOAM needed to import it, so it can be unit-tested anywhere. Units: the STL comes in millimetres,
the case is written in metres (SI), pressure is kinematic (m2/s2) as simpleFoam wants it.

Flow is along one coordinate axis (+x, -x, +y, ...). The part sits in a box wind tunnel; the side walls are slip walls.
"""
import math
import re
import struct

import numpy as np

FLUIDS = {
    "air":   {"rho": 1.225, "nu": 1.5e-5},
    "water": {"rho": 998.0, "nu": 1.0e-6},
}

# base_cells: cells across the reference length in the background mesh; surf: (min, max) refinement level on the part
# surface; feat: level on sharp edges; wake: level in the wake box; max_cells: snappyHexMesh hard cap.
QUALITY = {
    "coarse": {"base_cells": 8,  "surf": (1, 2), "feat": 2, "wake": 1, "max_cells": 400_000,   "n_iter": 250},
    "medium": {"base_cells": 12, "surf": (2, 3), "feat": 3, "wake": 2, "max_cells": 1_500_000, "n_iter": 400},
    "fine":   {"base_cells": 16, "surf": (3, 4), "feat": 4, "wake": 2, "max_cells": 4_000_000, "n_iter": 600},
}

AXES = {"x": 0, "y": 1, "z": 2}


# ------------------------------------------------------------------------------------------------ STL helpers
def read_stl(data: bytes) -> np.ndarray:
    """Binary or ASCII STL -> (n, 3, 3) float array of triangle corners (file units)."""
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data) and n > 0:
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84, count=n)
            return rec["v"].astype(float)
    text = data.decode("ascii", errors="ignore")
    nums = re.findall(r"vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", text)
    if not nums:
        raise ValueError("not a readable STL file (neither binary nor ASCII)")
    return np.asarray(nums, float).reshape(-1, 3, 3)


def write_ascii_stl(path: str, tris_m: np.ndarray, name: str = "part") -> None:
    nrm = np.cross(tris_m[:, 1] - tris_m[:, 0], tris_m[:, 2] - tris_m[:, 0])
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(ln > 0, nrm / np.where(ln > 0, ln, 1), 0)
    with open(path, "w") as fh:
        fh.write(f"solid {name}\n")
        for n, t in zip(nrm, tris_m):
            fh.write(f" facet normal {n[0]:.8g} {n[1]:.8g} {n[2]:.8g}\n  outer loop\n")
            for v in t:
                fh.write(f"   vertex {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n")
            fh.write("  endloop\n endfacet\n")
        fh.write(f"endsolid {name}\n")


def projected_area(tris: np.ndarray, axis: int, res: int = 420, max_raster_tris: int = 30000) -> float:
    """Frontal area seen along `axis` (same units squared as `tris`). Rasterised union for moderate meshes, the sum of
    front-facing projected triangles otherwise (exact for convex parts, an over-estimate when parts overlap in view)."""
    keep = [i for i in range(3) if i != axis]
    p2 = tris[:, :, keep]
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    a2 = 0.5 * np.abs((p2[:, 1, 0] - p2[:, 0, 0]) * (p2[:, 2, 1] - p2[:, 0, 1]) - (p2[:, 2, 0] - p2[:, 0, 0]) * (p2[:, 1, 1] - p2[:, 0, 1]))
    if len(tris) > max_raster_tris:
        front = nrm[:, axis] < 0
        return float(a2[front].sum()) if front.any() else float(a2.sum() / 2)
    lo, hi = p2.reshape(-1, 2).min(axis=0), p2.reshape(-1, 2).max(axis=0)
    span = np.maximum(hi - lo, 1e-12)
    px = span / res
    img = np.zeros((res, res), bool)
    for t in p2:
        tmin, tmax = t.min(axis=0), t.max(axis=0)
        i0, j0 = np.floor((tmin - lo) / px).astype(int).clip(0, res - 1)
        i1, j1 = np.floor((tmax - lo) / px).astype(int).clip(0, res - 1)
        gx, gy = np.meshgrid(lo[0] + (np.arange(i0, i1 + 1) + 0.5) * px[0], lo[1] + (np.arange(j0, j1 + 1) + 0.5) * px[1], indexing="ij")
        d = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
        if abs(d) < 1e-30:
            continue
        a = ((t[1, 1] - t[2, 1]) * (gx - t[2, 0]) + (t[2, 0] - t[1, 0]) * (gy - t[2, 1])) / d
        b = ((t[2, 1] - t[0, 1]) * (gx - t[2, 0]) + (t[0, 0] - t[2, 0]) * (gy - t[2, 1])) / d
        inside = (a >= -1e-9) & (b >= -1e-9) & (a + b <= 1 + 1e-9)
        img[i0:i1 + 1, j0:j1 + 1] |= inside
        # a triangle smaller than a pixel may miss every pixel centre: mark the pixel under its centroid
        if not inside.any():
            c = t.mean(axis=0)
            img[int(np.clip((c[0] - lo[0]) / px[0], 0, res - 1)), int(np.clip((c[1] - lo[1]) / px[1], 0, res - 1))] = True
    return float(img.sum() * px[0] * px[1])


# ------------------------------------------------------------------------------------------------ dictionary writer
def _val(v, ind):
    if isinstance(v, dict):
        return "\n" + _block(v, ind)
    if isinstance(v, (list, tuple)):
        if v and all(isinstance(x, dict) for x in v):
            pad = "    " * (ind + 1)
            return "\n" + "    " * ind + "(\n" + "".join(pad + "{\n" + _body(x, ind + 2) + pad + "}\n" for x in v) + "    " * ind + ")"
        return "(" + " ".join(_val(x, ind) if isinstance(x, (list, tuple)) else _scalar(x) for x in v) + ")"
    return _scalar(v)


def _scalar(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.10g}"
    return str(v)


def _body(d, ind):
    pad = "    " * ind
    out = ""
    for k, v in d.items():
        if isinstance(v, dict):
            out += f"{pad}{k}\n{pad}{{\n{_body(v, ind + 1)}{pad}}}\n"
        elif v is None:
            out += f"{pad}{k};\n"
        else:
            rendered = _val(v, ind)
            out += f"{pad}{k}{'' if rendered.startswith(chr(10)) else ' '}{rendered};\n"
    return out


def _block(d, ind):
    pad = "    " * ind
    return f"{pad}{{\n{_body(d, ind + 1)}{pad}}}"


def foam_file(cls: str, obj: str, body: dict, location: str = None) -> str:
    head = {"version": 2.0, "format": "ascii", "class": cls}
    if location:
        head["location"] = f'"{location}"'
    head["object"] = obj
    return "FoamFile\n{\n" + _body(head, 1) + "}\n\n" + _body(body, 0)


# ------------------------------------------------------------------------------------------------ geometry of the tunnel
def tunnel(tris_m: np.ndarray, axis: int, sign: int, q: dict, up=2.0, down=4.0, half=2.0):
    """Domain box around the part. L is the longest part dimension. Returns dict with domain min/max (m), cell counts,
    reference length, part bbox and a point that is certainly in the fluid."""
    lo, hi = tris_m.reshape(-1, 3).min(axis=0), tris_m.reshape(-1, 3).max(axis=0)
    ext = hi - lo
    L = float(ext.max())
    c = (lo + hi) / 2
    dmin, dmax = c - half * L, c + half * L
    # lateral: at least the part plus margin; along the flow: upstream `up` L, downstream `down` L
    for a in range(3):
        if a == axis:
            continue
        dmin[a] = min(dmin[a], lo[a] - 0.75 * L)
        dmax[a] = max(dmax[a], hi[a] + 0.75 * L)
    if sign > 0:
        dmin[axis], dmax[axis] = lo[axis] - up * L, hi[axis] + down * L
    else:
        dmin[axis], dmax[axis] = lo[axis] - down * L, hi[axis] + up * L
    dx = L / q["base_cells"]
    n = np.maximum(np.round((dmax - dmin) / dx).astype(int), 4)
    loc = c.copy()
    loc[axis] = (dmin[axis] + lo[axis]) / 2 if sign > 0 else (hi[axis] + dmax[axis]) / 2     # upstream of the part
    loc += np.array([0.0113, 0.0071, 0.0049]) * L                                            # keep off cell faces
    return {"dmin": dmin, "dmax": dmax, "n": n, "L": L, "lo": lo, "hi": hi, "centre": c, "dx": dx, "inside": loc}


def wake_box(t: dict, axis: int, sign: int):
    L, lo, hi, c = t["L"], t["lo"], t["hi"], t["centre"]
    bmin, bmax = c - 0.8 * L, c + 0.8 * L
    if sign > 0:
        bmin[axis], bmax[axis] = hi[axis] - 0.3 * L, min(hi[axis] + 2.5 * L, t["dmax"][axis] - 0.2 * L)
    else:
        bmin[axis], bmax[axis] = max(lo[axis] - 2.5 * L, t["dmin"][axis] + 0.2 * L), lo[axis] + 0.3 * L
    return np.maximum(bmin, t["dmin"] + 1e-6), np.minimum(bmax, t["dmax"] - 1e-6)


# ------------------------------------------------------------------------------------------------ the case files
def parse_direction(d) -> tuple:
    """'+x', '-z', 'x' or a unit vector along one axis -> (axis, sign)."""
    if isinstance(d, (list, tuple)):
        v = np.asarray(d, float)
        axis = int(np.argmax(np.abs(v)))
        if np.linalg.norm(np.delete(v, axis)) > 1e-6 * max(1.0, abs(v[axis])):
            raise ValueError("flow direction must be along one coordinate axis (e.g. '+x'); rotate the part instead")
        return axis, 1 if v[axis] >= 0 else -1
    s = str(d).strip().lower().replace(" ", "")
    sign = -1 if s.startswith("-") else 1
    s = s.lstrip("+-")
    if s not in AXES:
        raise ValueError(f"flow direction {d!r}: use +x, -x, +y, -y, +z or -z")
    return AXES[s], sign


def resolve_spec(spec: dict) -> dict:
    """Fill defaults and validate. Raises ValueError with a readable message."""
    s = dict(spec or {})
    fl = s.get("fluid", "air")
    if isinstance(fl, dict):
        rho, nu = float(fl["rho"]), float(fl["nu"])
    elif fl in FLUIDS:
        rho, nu = FLUIDS[fl]["rho"], FLUIDS[fl]["nu"]
    else:
        raise ValueError(f"fluid must be one of {sorted(FLUIDS)} or {{'rho':..,'nu':..}}")
    U = float(s.get("velocity_ms", 0))
    if U <= 0:
        raise ValueError("velocity_ms must be > 0")
    qn = s.get("quality", "coarse")
    if qn not in QUALITY:
        raise ValueError(f"quality must be one of {sorted(QUALITY)}")
    axis, sign = parse_direction(s.get("direction", "+x"))
    out = {"rho": rho, "nu": nu, "U": U, "quality": qn, "axis": axis, "sign": sign,
           "turbulence": s.get("turbulence", "auto"), "intensity": float(s.get("turbulence_intensity", 0.01)),
           "layers": bool(s.get("layers", False)), "relax": float(s.get("relax", 0.9)),
           "n_iter": int(s.get("max_iterations") or QUALITY[qn]["n_iter"]), "n_procs": max(1, int(s.get("n_procs", 1))),
           "max_cells": int(s.get("max_cells") or QUALITY[qn]["max_cells"]),
           "units": s.get("units", "mm")}
    if out["turbulence"] not in ("auto", "laminar", "kOmegaSST"):
        raise ValueError("turbulence must be auto, laminar or kOmegaSST")
    if out["units"] not in ("mm", "m"):
        raise ValueError("units must be mm or m")
    return out


def build_case(case_dir: str, tris_file_units: np.ndarray, spec: dict, foam_version: int = 1912) -> dict:
    """Write every file of the case into case_dir. Returns the derived numbers (Re, Aref, tunnel, patch names ...)."""
    import os
    r = resolve_spec(spec)
    scale = 1e-3 if r["units"] == "mm" else 1.0
    tris = tris_file_units * scale
    q = QUALITY[r["quality"]]
    axis, sign = r["axis"], r["sign"]
    t = tunnel(tris, axis, sign, q)
    L = t["L"]
    Re = r["U"] * L / r["nu"]
    turb = r["turbulence"] if r["turbulence"] != "auto" else ("laminar" if Re < 2000 else "kOmegaSST")
    aref = projected_area(tris, axis)
    for sub in ("0", "constant/triSurface", "system"):
        os.makedirs(os.path.join(case_dir, sub), exist_ok=True)
    write_ascii_stl(os.path.join(case_dir, "constant/triSurface/part.stl"), tris, "part")

    def w(rel, text):
        with open(os.path.join(case_dir, rel), "w") as fh:
            fh.write(text)

    dmin, dmax, n = t["dmin"], t["dmax"], t["n"]
    v = [(dmin[0], dmin[1], dmin[2]), (dmax[0], dmin[1], dmin[2]), (dmax[0], dmax[1], dmin[2]), (dmin[0], dmax[1], dmin[2]),
         (dmin[0], dmin[1], dmax[2]), (dmax[0], dmin[1], dmax[2]), (dmax[0], dmax[1], dmax[2]), (dmin[0], dmax[1], dmax[2])]
    face = {("x", -1): (0, 4, 7, 3), ("x", 1): (1, 2, 6, 5), ("y", -1): (0, 1, 5, 4), ("y", 1): (3, 7, 6, 2),
            ("z", -1): (0, 3, 2, 1), ("z", 1): (4, 5, 6, 7)}
    an = "xyz"[axis]
    inlet, outlet = face[(an, -sign)], face[(an, sign)]
    sides = [face[(a, s_)] for a in "xyz" if a != an for s_ in (-1, 1)]
    # blockMeshDict has syntax the generic writer does not do (inline hex, nested boundary) - write it by hand
    f2s = lambda f: "(" + " ".join(map(str, f)) + ")"
    w("system/blockMeshDict", foam_file("dictionary", "blockMeshDict", {}) + f"""scale 1;
vertices
(
{chr(10).join('    (%.9g %.9g %.9g)' % p for p in v)}
);
blocks ( hex (0 1 2 3 4 5 6 7) ({n[0]} {n[1]} {n[2]}) simpleGrading (1 1 1) );
edges ();
boundary
(
    inlet  {{ type patch; faces ({f2s(inlet)}); }}
    outlet {{ type patch; faces ({f2s(outlet)}); }}
    sides  {{ type patch; faces ({' '.join(f2s(f) for f in sides)}); }}
);
mergePatchPairs ();
""")

    w("system/surfaceFeatureExtractDict", foam_file("dictionary", "surfaceFeatureExtractDict", {
        "part.stl": {"extractionMethod": "extractFromSurface", "includedAngle": 150, "subsetFeatures": {"nonManifoldEdges": False, "openEdges": True}, "writeObj": False}}))

    wmin, wmax = wake_box(t, axis, sign)
    layer_ctl = {"relativeSizes": True, "layers": {"part": {"nSurfaceLayers": 3}}, "expansionRatio": 1.3, "finalLayerThickness": 0.5,
                 "minThickness": 0.05, "nGrow": 0, "featureAngle": 130, "nRelaxIter": 5, "nSmoothSurfaceNormals": 1,
                 "nSmoothNormals": 3, "nSmoothThickness": 10, "maxFaceThicknessRatio": 0.5, "maxThicknessToMedialRatio": 0.3,
                 "minMedialAxisAngle": 90, "nBufferCellsNoExtrude": 0, "nLayerIter": 50}
    w("system/snappyHexMeshDict", foam_file("dictionary", "snappyHexMeshDict", {
        "castellatedMesh": True, "snap": True, "addLayers": r["layers"],
        "geometry": {"part.stl": {"type": "triSurfaceMesh", "name": "part"},
                     "wakeBox": {"type": "searchableBox", "min": tuple(wmin), "max": tuple(wmax)}},
        "castellatedMeshControls": {
            "maxLocalCells": min(r["max_cells"], 2_000_000), "maxGlobalCells": r["max_cells"], "minRefinementCells": 10,
            "maxLoadUnbalance": 0.1, "nCellsBetweenLevels": 3,
            "features": [{"file": '"part.eMesh"', "level": q["feat"]}],
            "refinementSurfaces": {"part": {"level": q["surf"], "patchInfo": {"type": "wall"}}},
            "resolveFeatureAngle": 30,
            "refinementRegions": {"wakeBox": {"mode": "inside", "levels": [(1e15, q["wake"])]}},
            "locationInMesh": tuple(t["inside"]), "allowFreeStandingZoneFaces": True},
        "snapControls": {"nSmoothPatch": 3, "tolerance": 2.0, "nSolveIter": 40, "nRelaxIter": 5, "nFeatureSnapIter": 10,
                         "implicitFeatureSnap": False, "explicitFeatureSnap": True, "multiRegionFeatureSnap": False},
        "addLayersControls": layer_ctl,
        "meshQualityControls": {"maxNonOrtho": 65, "maxBoundarySkewness": 20, "maxInternalSkewness": 4, "maxConcave": 80,
                                "minVol": 1e-13, "minTetQuality": 1e-15, "minArea": -1, "minTwist": 0.02, "minDeterminant": 0.001,
                                "minFaceWeight": 0.05, "minVolRatio": 0.01, "minTriangleTwist": -1, "nSmoothScale": 4, "errorReduction": 0.75},
        "writeFlags": [], "mergeTolerance": 1e-6}))

    # Forces and wall shear are computed by foam_post.py from the written fields, not by OpenFOAM function objects:
    # some packaged builds (e.g. Ubuntu's v1912) crash on any function object. Fields are written every write_int
    # iterations and always at the end (n_iter is a multiple of write_int), so a timeout still leaves usable results.
    write_int = max(25, r["n_iter"] // 5)
    r["n_iter"] = int(math.ceil(r["n_iter"] / write_int) * write_int)
    c = t["centre"]
    w("system/controlDict", foam_file("dictionary", "controlDict", {
        "application": "simpleFoam", "startFrom": "startTime", "startTime": 0, "stopAt": "endTime", "endTime": r["n_iter"],
        "deltaT": 1, "writeControl": "timeStep", "writeInterval": write_int, "purgeWrite": 2, "writeFormat": "ascii",
        "writePrecision": 8, "writeCompression": "off", "timeFormat": "general", "timePrecision": 6, "runTimeModifiable": False}))

    w("system/fvSchemes", foam_file("dictionary", "fvSchemes", {
        "ddtSchemes": {"default": "steadyState"},
        "gradSchemes": {"default": "Gauss linear", "limited": "cellLimited Gauss linear 1", "grad(U)": "$limited",
                        "grad(k)": "$limited", "grad(omega)": "$limited"},
        "divSchemes": {"default": "none", "div(phi,U)": "bounded Gauss linearUpwind limited",
                       "turbulence": "bounded Gauss limitedLinear 1", "div(phi,k)": "$turbulence", "div(phi,omega)": "$turbulence",
                       "div((nuEff*dev2(T(grad(U)))))": "Gauss linear"},
        "laplacianSchemes": {"default": "Gauss linear corrected"}, "interpolationSchemes": {"default": "linear"},
        "snGradSchemes": {"default": "corrected"}, "wallDist": {"method": "meshWave"}}))
    w("system/fvSolution", foam_file("dictionary", "fvSolution", {
        "solvers": {"p": {"solver": "GAMG", "smoother": "GaussSeidel", "tolerance": 1e-10, "relTol": 0.1},
                    '"(U|k|omega)"': {"solver": "smoothSolver", "smoother": "symGaussSeidel", "tolerance": 1e-8, "relTol": 0.1}},
        "SIMPLE": {"nNonOrthogonalCorrectors": 0, "consistent": True,
                   "residualControl": {"p": 1e-4, "U": 1e-4, '"(k|omega)"': 1e-4}},
        "relaxationFactors": {"equations": {"U": r["relax"], '".*"': r["relax"]}}}))
    if r["n_procs"] > 1:
        # geometric split across the two lateral axes (the refined cells sit around the part, so this stays balanced);
        # 'scotch' is not available in every packaged build
        k = r["n_procs"]
        a = max(d for d in range(1, int(math.isqrt(k)) + 1) if k % d == 0)
        split = [1, 1, 1]
        lat = [i for i in range(3) if i != axis]
        split[lat[0]], split[lat[1]] = k // a, a
        w("system/decomposeParDict", foam_file("dictionary", "decomposeParDict", {
            "numberOfSubdomains": k, "method": "simple", "simpleCoeffs": {"n": tuple(split), "delta": 0.001}}))

    w("constant/transportProperties", foam_file("dictionary", "transportProperties", {"transportModel": "Newtonian", "nu": r["nu"]}))
    sim = {"simulationType": "laminar"} if turb == "laminar" else {
        "simulationType": "RAS", "RAS": {"RASModel": "kOmegaSST", "turbulence": True, "printCoeffs": True}}
    w("constant/momentumTransport" if foam_version >= 2012 else "constant/turbulenceProperties",
      foam_file("dictionary", "momentumTransport" if foam_version >= 2012 else "turbulenceProperties", sim))

    Uvec = [0.0, 0.0, 0.0]
    Uvec[axis] = sign * r["U"]
    k_in = 1.5 * (r["intensity"] * r["U"]) ** 2
    om_in = k_in / (10.0 * r["nu"])                      # turbulent viscosity ratio 10
    zero3 = (0, 0, 0)
    w("0/U", foam_file("volVectorField", "U", {
        "dimensions": "[0 1 -1 0 0 0 0]", "internalField": "uniform " + _val(tuple(Uvec), 0),
        "boundaryField": {"inlet": {"type": "fixedValue", "value": "uniform " + _val(tuple(Uvec), 0)},
                          "outlet": {"type": "inletOutlet", "inletValue": "uniform (0 0 0)", "value": "uniform " + _val(tuple(Uvec), 0)},
                          "sides": {"type": "slip"}, "part": {"type": "noSlip"}}}, "0"))
    w("0/p", foam_file("volScalarField", "p", {
        "dimensions": "[0 2 -2 0 0 0 0]", "internalField": "uniform 0",
        "boundaryField": {"inlet": {"type": "zeroGradient"}, "outlet": {"type": "fixedValue", "value": "uniform 0"},
                          "sides": {"type": "zeroGradient"}, "part": {"type": "zeroGradient"}}}, "0"))
    if turb != "laminar":
        def scal(name, dims, val, wall):
            w(f"0/{name}", foam_file("volScalarField", name, {
                "dimensions": dims, "internalField": f"uniform {val:.8g}",
                "boundaryField": {"inlet": {"type": "fixedValue", "value": f"uniform {val:.8g}"},
                                  "outlet": {"type": "inletOutlet", "inletValue": f"uniform {val:.8g}", "value": f"uniform {val:.8g}"},
                                  "sides": {"type": "zeroGradient"}, "part": {"type": wall, "value": f"uniform {val:.8g}"}}}, "0"))
        scal("k", "[0 2 -2 0 0 0 0]", k_in, "kqRWallFunction")
        scal("omega", "[0 0 -1 0 0 0 0]", om_in, "omegaWallFunction")
        w("0/nut", foam_file("volScalarField", "nut", {
            "dimensions": "[0 2 -1 0 0 0 0]", "internalField": "uniform 0",
            "boundaryField": {"inlet": {"type": "calculated", "value": "uniform 0"}, "outlet": {"type": "calculated", "value": "uniform 0"},
                              "sides": {"type": "calculated", "value": "uniform 0"}, "part": {"type": "nutkWallFunction", "value": "uniform 0"}}}, "0"))

    flow_dir = [0.0, 0.0, 0.0]
    flow_dir[axis] = float(sign)
    return {"Re": Re, "L_ref_m": L, "A_ref_m2": aref, "turbulence": turb, "rho": r["rho"], "nu": r["nu"], "U": r["U"],
            "flow_dir": flow_dir, "axis": axis, "sign": sign, "q_dyn_pa": 0.5 * r["rho"] * r["U"] ** 2,
            "cell_estimate_background": int(np.prod(n)), "tunnel_min_m": [float(x) for x in dmin], "tunnel_max_m": [float(x) for x in dmax],
            "centre_m": [float(x) for x in c], "blockage": float(aref / max(1e-12, (dmax[(axis + 1) % 3] - dmin[(axis + 1) % 3]) * (dmax[(axis + 2) % 3] - dmin[(axis + 2) % 3]))),
            "n_iter": r["n_iter"], "write_interval": write_int, "n_procs": r["n_procs"], "quality": r["quality"], "layers": r["layers"], "scale_to_m": scale,
            "n_triangles": int(len(tris))}
