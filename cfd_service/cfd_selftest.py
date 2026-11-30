"""Known-answer check of the OpenFOAM install + our result readers: laminar plane Poiseuille flow.

Fully developed flow between parallel plates has dp = 12 * nu * U_mean * L / h^2 (kinematic). The channel is 2-D (one
cell thick, empty front/back). A uniform inlet adds a small entrance loss, so the accepted ratio is 0.93-1.10.
"""
import os
import shutil
import tempfile
import time

import numpy as np

import foam_case as FC
import foam_post as FP


def channel_selftest(sh, foam_version=1912):
    t0 = time.time()
    L, h, th, nu, Um = 0.3, 0.01, 0.001, 1.5e-5, 0.05
    nx, ny = 300, 40
    d = tempfile.mkdtemp(prefix="cfd_selftest_")
    try:
        for sub in ("0", "constant", "system"):
            os.makedirs(os.path.join(d, sub))
        w = lambda rel, txt: open(os.path.join(d, rel), "w").write(txt)
        w("system/blockMeshDict", FC.foam_file("dictionary", "blockMeshDict", {}) + f"""scale 1;
vertices ((0 0 0) ({L} 0 0) ({L} {h} 0) (0 {h} 0) (0 0 {th}) ({L} 0 {th}) ({L} {h} {th}) (0 {h} {th}));
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1) simpleGrading (1 1 1) );
edges ();
boundary
(
    inlet {{ type patch; faces ((0 4 7 3)); }}
    outlet {{ type patch; faces ((1 2 6 5)); }}
    walls {{ type wall; faces ((0 1 5 4) (3 7 6 2)); }}
    frontAndBack {{ type empty; faces ((0 3 2 1) (4 5 6 7)); }}
);
mergePatchPairs ();
""")
        w("system/controlDict", FC.foam_file("dictionary", "controlDict", {
            "application": "simpleFoam", "startFrom": "startTime", "startTime": 0, "stopAt": "endTime", "endTime": 600, "deltaT": 1,
            "writeControl": "timeStep", "writeInterval": 600, "writeFormat": "ascii", "writePrecision": 8, "timeFormat": "general",
            "timePrecision": 6, "runTimeModifiable": False}))
        w("system/fvSchemes", FC.foam_file("dictionary", "fvSchemes", {
            "ddtSchemes": {"default": "steadyState"}, "gradSchemes": {"default": "Gauss linear"},
            "divSchemes": {"default": "none", "div(phi,U)": "bounded Gauss linearUpwind grad(U)", "div((nuEff*dev2(T(grad(U)))))": "Gauss linear"},
            "laplacianSchemes": {"default": "Gauss linear corrected"}, "interpolationSchemes": {"default": "linear"},
            "snGradSchemes": {"default": "corrected"}}))
        w("system/fvSolution", FC.foam_file("dictionary", "fvSolution", {
            "solvers": {"p": {"solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-10, "relTol": 0.01},
                        "U": {"solver": "smoothSolver", "smoother": "symGaussSeidel", "tolerance": 1e-10, "relTol": 0.01}},
            "SIMPLE": {"nNonOrthogonalCorrectors": 0, "consistent": True, "residualControl": {"p": 1e-7, "U": 1e-8}},
            "relaxationFactors": {"equations": {"U": 0.9}}}))
        w("constant/transportProperties", FC.foam_file("dictionary", "transportProperties", {"transportModel": "Newtonian", "nu": nu}))
        sim = {"simulationType": "laminar"}
        w("constant/momentumTransport" if foam_version >= 2012 else "constant/turbulenceProperties",
          FC.foam_file("dictionary", "momentumTransport" if foam_version >= 2012 else "turbulenceProperties", sim))
        w("0/U", FC.foam_file("volVectorField", "U", {
            "dimensions": "[0 1 -1 0 0 0 0]", "internalField": "uniform (0 0 0)",
            "boundaryField": {"inlet": {"type": "fixedValue", "value": f"uniform ({Um} 0 0)"}, "outlet": {"type": "zeroGradient"},
                              "walls": {"type": "noSlip"}, "frontAndBack": {"type": "empty"}}}, "0"))
        w("0/p", FC.foam_file("volScalarField", "p", {
            "dimensions": "[0 2 -2 0 0 0 0]", "internalField": "uniform 0",
            "boundaryField": {"inlet": {"type": "zeroGradient"}, "outlet": {"type": "fixedValue", "value": "uniform 0"},
                              "walls": {"type": "zeroGradient"}, "frontAndBack": {"type": "empty"}}}, "0"))
        rc, to = sh(d, "blockMesh", "log.blockMesh", 120)
        if rc != 0:
            return {"ok": False, "stage": "blockMesh", "reason": open(os.path.join(d, "log.blockMesh"), errors="ignore").read()[-400:]}
        rc, to = sh(d, "simpleFoam", "log.simpleFoam", 240)
        if rc != 0:
            return {"ok": False, "stage": "simpleFoam", "reason": ("timeout" if to else open(os.path.join(d, "log.simpleFoam"), errors="ignore").read()[-400:])}
        t = FP.latest_time(d)
        bnd = FP.read_boundary(d)
        owner = FP.read_labels(os.path.join(d, "constant/polyMesh/owner"))
        p = FP.read_internal(os.path.join(d, t, "p"), 1)
        U = FP.read_internal(os.path.join(d, t, "U"), 3)
        inl = bnd["inlet"]
        cells = owner[inl["startFace"]:inl["startFace"] + inl["nFaces"]]
        p_in = float(np.mean(p[cells]))
        dp_exact = 12.0 * nu * Um * L / h ** 2
        ratio = p_in / dp_exact
        conv = FP.parse_log(open(os.path.join(d, "log.simpleFoam"), errors="ignore").read())
        umax = float(np.max(U[:, 0]))
        # wall shear: exact tau_w = nu * 6 * Um / h per wall (kinematic). Checks the sign and size of foam_post's viscous force.
        info = {"rho": 1.0, "nu": nu, "flow_dir": [1.0, 0.0, 0.0], "centre_m": [L / 2, h / 2, th / 2], "q_dyn_pa": 0.5 * Um ** 2,
                "A_ref_m2": h * th, "L_ref_m": L, "scale_to_m": 1.0}
        wsum, _surf = FP.wall_loads(d, info, patch="walls", time_name=t)
        fx_expected = 2.0 * 6.0 * nu * Um / h * L * th
        shear_ratio = wsum["force_viscous_n"][0] / fx_expected
        ok = 0.93 <= ratio <= 1.10 and 1.4 <= umax / Um <= 1.55 and not conv["diverged"] and 0.95 <= shear_ratio <= 1.05
        return {"ok": bool(ok), "case": "laminar plane Poiseuille channel (300x40 cells)", "p_inlet_m2s2": p_in, "p_expected_m2s2": dp_exact,
                "pressure_drop_ratio": round(ratio, 4), "accept": "0.93 to 1.10", "umax_over_umean": round(umax / Um, 4), "umax_expected": 1.5, "wall_shear_ratio": round(shear_ratio, 4), "wall_shear_accept": "0.95 to 1.05",
                "iterations": conv["iterations"], "converged": conv["converged"], "seconds": round(time.time() - t0, 1)}
    finally:
        shutil.rmtree(d, ignore_errors=True)
