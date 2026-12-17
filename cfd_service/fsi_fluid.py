"""preCICE participant 'Fluid': OpenFOAM simpleFoam, driven through the preCICE Python bindings (no compiled adapter).

Steady / quasi-static FSI as ONE implicit time window (see fsi_precice.py).  Per coupling iteration:
    read the wall displacement  ->  move the OpenFOAM mesh (mesh_motion.MeshMotion, always from the reference points)
    ->  run simpleFoam for a few iterations, continuing from the last written time  ->  integrate the wall traction
    ->  write the nodal force (N) on every wall face.
Iteration 1 sees a zero displacement, so it is the rigid (one-way) solution that /fsi-run already computed.

Run as:  python fsi_fluid.py config.json      (config written by fsi_precice.run_fsi)
Needs numpy, scipy and pyprecice in the Python that runs it (PRECICE_PYTHON), and the OpenFOAM environment in `bashrc`.
"""
import json
import os
import re
import signal
import subprocess
import sys
import time

import numpy as np
import precice

import foam_post as FP
from mesh_motion import MeshMotion


def _sh(case, bashrc, cmd, log, timeout):
    p = subprocess.Popen(["bash", "-c", f'source "{bashrc}" >/dev/null 2>&1; {cmd} > "{log}" 2>&1'], cwd=case, start_new_session=True)
    try:
        return p.wait(timeout=max(5.0, timeout))
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
        raise RuntimeError(f"'{cmd}' exceeded {timeout:.0f} s")


def _set_run_window(case, start_time, n_iter):
    """controlDict: continue from the latest written time for n_iter more SIMPLE iterations and write at the end."""
    path = os.path.join(case, "system/controlDict")
    txt = open(path).read()
    for key, val in (("startFrom", "latestTime"), ("endTime", str(int(float(start_time)) + int(n_iter))), ("writeInterval", str(int(n_iter)))):
        if re.search(rf"^\s*{key}\s+[^;]+;", txt, re.M):
            txt = re.sub(rf"^(\s*){key}\s+[^;]+;", rf"\g<1>{key} {val};", txt, count=1, flags=re.M)
        else:
            txt = txt.replace("FoamFile", f"{key} {val};\nFoamFile", 1)
    open(path, "w").write(txt)


def main(cfg_path):
    cfg = json.load(open(cfg_path))
    case, info, bashrc, patch, out_dir = cfg["case_dir"], cfg["info"], cfg["bashrc"], cfg.get("patch", "part"), cfg["work_dir"]
    n_inner = int(cfg.get("iterations_per_coupling", 60))
    iter_timeout = float(cfg.get("iteration_timeout_s", 300))
    k = 1.0 / info["scale_to_m"] if info.get("scale_to_m") else 1000.0             # metres -> file units (mm)

    mover = MeshMotion(case, patch)
    summary, surf = FP.wall_loads(case, info, patch)                               # the converged rigid solution
    face_xyz = surf[:, 0:3].astype(float)                                          # reference face centres (mm); stays fixed during the run
    wall_xyz = mover.wall_xyz * k                                                  # reference wall points (mm)

    part = precice.Participant("Fluid", cfg["precice_config"], 0, 1)
    fid = part.set_mesh_vertices("Fluid-Force-Mesh", face_xyz)
    did = part.set_mesh_vertices("Fluid-Disp-Mesh", wall_xyz)
    part.initialize()
    dt = part.get_max_time_step_size()

    hist, it, max_move = [], 0, 0.0
    while part.is_coupling_ongoing():
        it += 1
        t0 = time.time()
        part.requires_writing_checkpoint()           # mandatory every iteration; OpenFOAM keeps marching, only the wall position is iterated
        disp_mm = np.asarray(part.read_data("Fluid-Disp-Mesh", "Displacement", did, dt), float)
        moved = mover.apply(disp_mm / k)             # metres
        max_move = max(max_move, float(np.linalg.norm(disp_mm, axis=1).max()) if len(disp_mm) else 0.0)
        t_prev = FP.latest_time(case)
        _set_run_window(case, t_prev, n_inner)
        rc = _sh(case, bashrc, "simpleFoam", f"log.simpleFoam.{it}", iter_timeout)
        log = open(os.path.join(case, f"log.simpleFoam.{it}"), errors="ignore").read()
        conv = FP.parse_log(log)
        if conv["diverged"] or rc != 0:
            raise RuntimeError(f"simpleFoam {'diverged' if conv['diverged'] else 'failed'} in coupling iteration {it} "
                               f"(wall moved up to {moved * k:.4g} mm): " + " | ".join(log.strip().splitlines()[-4:])[:400])
        summary, surf = FP.wall_loads(case, info, patch)
        F = surf[:, 4:7] * surf[:, 3:4]              # traction (MPa) x area (mm2) = N on the part, face by face
        part.write_data("Fluid-Force-Mesh", "Force", fid, F)
        part.advance(dt)
        part.requires_reading_checkpoint()
        dt = part.get_max_time_step_size() if part.is_coupling_ongoing() else dt
        hist.append({"iteration": it, "force_out_n": [round(float(v), 6) for v in F.sum(axis=0)], "drag_n": round(float(summary["drag_n"]), 6),
                     "wall_move_mm": round(float(np.linalg.norm(disp_mm, axis=1).max()) if len(disp_mm) else 0.0, 6),
                     "simple_iterations": conv["iterations"], "seconds": round(time.time() - t0, 1)})
        json.dump({"history": hist}, open(os.path.join(out_dir, "fluid_progress.json"), "w"))
    part.finalize()
    np.save(os.path.join(out_dir, "fluid_surface.npy"), surf)
    summary = dict(summary, max_wall_displacement_mm=round(max_move, 6))
    json.dump({"history": hist, "iterations": it, "summary": summary}, open(os.path.join(out_dir, "fluid_result.json"), "w"))


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as e:
        open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "fluid_error.txt"), "w").write(f"{type(e).__name__}: {e}")
        raise
