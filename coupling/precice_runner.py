"""python -m coupling.precice_runner config.json -- one participant of a Coupling run through preCICE (see precice_engine.py)."""
import importlib
import json
import sys

import numpy as np


def main(cfg_path):
    import precice
    cfg = json.load(open(cfg_path))
    mod, _, cls = cfg["adapter"].partition(":")
    ad = getattr(importlib.import_module(mod), cls)(**cfg["kwargs"])
    info = ad.info()
    role = cfg["role"]
    part = precice.Participant(role, cfg["xml"], 0, 1)
    mname = lambda m: f"{role}.{m}"
    ids = {m: part.set_mesh_vertices(mname(m), np.asarray(pts, float)) for m, pts in info["meshes"].items()}
    ad.initialize()
    part.initialize()
    dt = part.get_max_time_step_size()
    state, out, its, cur = None, {}, [], 0
    while part.is_coupling_ongoing():
        if part.requires_writing_checkpoint():
            state = ad.save_state()
            if cur:
                its.append(cur)
            cur = 0
        inputs = {}
        for d, m in info["read"].items():
            v = np.asarray(part.read_data(mname(m), d, ids[m], dt), float)
            inputs[d] = v.reshape(len(ids[m]), -1)
        out = ad.advance(dt, inputs)
        cur += 1
        for d, m in info["write"].items():
            part.write_data(mname(m), d, ids[m], np.asarray(out[d], float).reshape(len(ids[m]), -1) if int(info["dim"].get(d, 3)) > 1 else np.asarray(out[d], float).reshape(-1))
        part.advance(dt)
        if part.requires_reading_checkpoint():
            ad.restore_state(state)
    if cur:
        its.append(cur)
    part.finalize()
    ad.finalize()
    json.dump({"outputs": {d: np.asarray(v, float).tolist() for d, v in out.items()}, "iterations_per_window": its}, open(cfg["out"], "w"))


if __name__ == "__main__":
    main(sys.argv[1])
