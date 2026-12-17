"""python -m coupling.worker "pkg.module:Class" '{"kwarg": 1}'   -- serves one adapter over stdin/stdout (see RemoteParticipant)."""
import importlib
import json
import os
import sys

import numpy as np


def _load(spec, kwargs):
    mod, _, cls = spec.partition(":")
    return getattr(importlib.import_module(mod), cls)(**kwargs)


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)          # the protocol channel
    os.dup2(2, 1)                                           # anything the solver prints to stdout goes to stderr (the log)
    sys.stdout = sys.stderr
    send = lambda obj: (proto.write("@@" + json.dumps(obj) + "\n"), proto.flush())
    adapter = _load(sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})
    states, n = {}, 0
    for line in sys.stdin:
        try:
            m = json.loads(line)
            op = m["op"]
            if op == "info":
                i = adapter.info()
                send({"info": {"meshes": {k: np.asarray(v).tolist() for k, v in i["meshes"].items()}, "read": i["read"], "write": i["write"], "dim": i["dim"]}})
            elif op == "initialize":
                adapter.initialize()
                send({"ok": True})
            elif op == "advance":
                out = adapter.advance(m["dt"], {k: np.asarray(v, float) for k, v in m["inputs"].items()})
                send({"outputs": {k: np.asarray(v, float).tolist() for k, v in out.items()}})
            elif op == "save_state":
                n += 1
                states[n] = adapter.save_state()
                send({"token": n})
            elif op == "restore_state":
                adapter.restore_state(states[m["token"]])
                send({"ok": True})
            elif op == "finalize":
                adapter.finalize()
                send({"ok": True})
                break
            else:
                send({"error": f"unknown op {op!r}"})
        except Exception as e:                                # report, keep serving: the driver decides what to do
            import traceback
            traceback.print_exc()
            send({"error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
