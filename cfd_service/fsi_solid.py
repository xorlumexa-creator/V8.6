"""preCICE participant 'Solid': CalculiX through the analysis service (static, linear).

Per coupling iteration: read the nodal forces from preCICE -> one static solve with those forces -> write the displacement of every
surface node back. Nodes are matched by position, so a re-meshed model still works.
Run as:  python fsi_solid.py config.json
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

import numpy as np
import precice
from scipy.spatial import cKDTree


def post_solve(url, key, step_path, case, timeout):
    b = uuid.uuid4().hex
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="case_file"; filename="case.json"\r\nContent-Type: application/json\r\n\r\n'.encode(), json.dumps(case).encode(), b"\r\n",
             f'--{b}\r\nContent-Disposition: form-data; name="step"; filename="part.step"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode(),
             open(step_path, "rb").read(), f"\r\n--{b}--\r\n".encode()]
    req = urllib.request.Request(url.rstrip("/") + "/solve", data=b"".join(parts),
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}", "X-API-KEY": key or ""})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"solver service HTTP {e.code}: {e.read().decode(errors='ignore')[:300]}")


def main(cfg_path):
    cfg = json.load(open(cfg_path))
    xyz = np.asarray(cfg["solid_xyz_mm"], float)
    out_dir = cfg["work_dir"]
    part = precice.Participant("Solid", cfg["precice_config"], 0, 1)
    vid = part.set_mesh_vertices("Solid-Mesh", xyz)
    part.initialize()
    dt = part.get_max_time_step_size()
    hist, it, prev, last = [], 0, None, None
    while part.is_coupling_ongoing():
        it += 1
        t0 = time.time()
        part.requires_writing_checkpoint()          # mandatory every iteration; the solid is stateless (linear static)
        F = np.asarray(part.read_data("Solid-Mesh", "Force", vid, dt), float)
        case = dict(cfg["base_case"])
        case["nodal_forces"] = {"xyz_mm": xyz.tolist(), "f_n": F.tolist()}
        case["return_field"] = True
        r = post_solve(cfg["solver_url"], cfg.get("api_key", ""), cfg["step_path"], case, cfg.get("timeout_s", 300))
        if not r.get("ok"):
            raise RuntimeError(f"solver service [{r.get('stage')}]: {r.get('reason')}")
        res = r["result"]
        fld = res["field"]
        fx, fd = np.asarray(fld["xyz_mm"], float), np.asarray(fld["disp_mm"], float)
        _, nn = cKDTree(fx).query(xyz)
        D = fd[nn]
        part.write_data("Solid-Mesh", "Displacement", vid, D)
        part.advance(dt)
        part.requires_reading_checkpoint()
        dt = part.get_max_time_step_size() if part.is_coupling_ongoing() else dt
        change = None if prev is None else float(np.linalg.norm(D - prev) / max(np.linalg.norm(D), 1e-12))
        prev, last = D, res
        hist.append({"iteration": it, "force_in_n": [round(float(v), 5) for v in F.sum(axis=0)], "max_disp_mm": round(float(np.linalg.norm(D, axis=1).max()), 5),
                     "von_mises_mpa": round(float(res["vm_mpa"]), 4), "relative_change": None if change is None else round(change, 6),
                     "seconds": round(time.time() - t0, 1)})
        json.dump({"history": hist}, open(os.path.join(out_dir, "solid_progress.json"), "w"))
    part.finalize()
    json.dump({"history": hist, "iterations": it, "last": {k: v for k, v in last.items() if k in ("vm_mpa", "disp_mm", "hotspot_xyz_mm", "field", "mesh", "bc_check")}},
              open(os.path.join(out_dir, "solid_result.json"), "w"))


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as e:
        open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "solid_error.txt"), "w").write(f"{type(e).__name__}: {e}")
        raise
