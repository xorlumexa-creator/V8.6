"""Coupling-layer endpoints for the Lumexa backend.

  GET /coupling-status     what can run here: engines (native, real preCICE), adapters (Code_Aster, CFD surface, PyChrono, Elmer), mappings, accelerations
  GET /coupling-selftest   known-answer coupled problems (?quick=0 adds real preCICE, PyChrono and Code_Aster runs when they are available)

Nothing here needs preCICE / PyChrono / Elmer to import: each is probed in its own interpreter (PRECICE_PYTHON, default: this one) and reported as
unavailable when absent.  The self-test never reports a solver it could not run as passed - it lists it under `skipped` with the reason.
"""
import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

_PROBE = {}
_PRECICE_V = "m.get_version_information().decode().split(';')[0]"
_CHRONO_V = "__import__('importlib.metadata').metadata.version('pychrono')"
_LOCK = threading.Lock()


def _python():
    return os.environ.get("PRECICE_PYTHON") or sys.executable


def _probe(module, version_expr="''"):
    """Import `module` in the coupling interpreter; -> {available, version, python, error?}.  Cached (an import in another env costs ~1 s).
    version_expr is evaluated in the child with the module bound to `m`."""
    py = _python()
    key = (py, module)
    if key in _PROBE:
        return _PROBE[key]
    code = ("import json\nimport " + module + " as m\n"
            "try:\n    v = str(" + version_expr + ")\nexcept Exception:\n    v = ''\nprint(json.dumps({'v': v}))")
    out = {"available": False, "python": py}
    try:
        r = subprocess.run([py, "-I", "-c", code], capture_output=True, text=True, timeout=60)
        if r.returncode == 0:
            out.update(available=True, version=json.loads(r.stdout.strip().splitlines()[-1])["v"])
        else:
            out["error"] = (r.stderr.strip().splitlines() or ["import failed"])[-1][:200]
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    _PROBE[key] = out
    return out


def _solver_health():
    url = (os.environ.get("CCX_SERVICE_URL") or "").rstrip("/")
    if not url:
        return {"available": False, "error": "CCX_SERVICE_URL is not set"}
    try:
        req = urllib.request.Request(url + "/health", headers={"x-api-key": os.environ.get("CCX_API_KEY", "")})
        h = json.load(urllib.request.urlopen(req, timeout=8))
        return {"available": bool(h.get("ok")), "url": url, "solver": h.get("solver"), "code_aster": h.get("code_aster"), "threads": h.get("threads")}
    except Exception as e:
        return {"available": False, "url": url, "error": f"{type(e).__name__}: {e}"[:200]}


def _elmer():
    """Elmer is reported as available only after its own known-answer self-test passed on this machine (it has never been run by the developers: see adapters/elmer.py)."""
    from .adapters import elmer
    found = elmer.find_elmer()
    out = {"available": False, "binary": found[0] if found else None, "experimental": True}
    if not found:
        out["note"] = "ElmerSolver / ElmerGrid not installed"
    else:
        out["available"] = elmer.available()
        out["note"] = "self-test passed" if out["available"] else "installed, but the known-answer self-test did not pass: " + str(elmer.selftest().get("error") or "see /coupling-selftest")
    return out


def status():
    pre, chrono = _probe("precice", _PRECICE_V), _probe("pychrono", _CHRONO_V)
    solver = _solver_health()
    return {
        "engines": {"native": {"available": True, "schemes": ["serial-explicit", "parallel-explicit", "serial-implicit", "parallel-implicit"]},
                    "precice": dict(pre, note="same Coupling run through real preCICE (config XML generated), for cross-checks and large cases")},
        "adapters": {"code_aster": solver, "cfd_surface": {"available": True, "note": "OpenFOAM / SU2 surface loads through the CFD service"},
                     "pychrono": chrono, "elmer": _elmer()},
        "mappings": ["nearest", "idw", "rbf"], "data_kinds": ["consistent", "conservative"],
        "accelerations": ["none", "constant", "aitken", "iqn-ils"],
        "python": _python(),
    }


def _bench(name, fn, skipped, results, **kw):
    t0 = time.time()
    try:
        r = fn(**kw)
        r["seconds"] = round(time.time() - t0, 2)
        results.append(r)
    except Exception as e:
        results.append({"name": name, "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}", "seconds": round(time.time() - t0, 2)})


def selftest(quick=True):
    from . import benchmarks as B
    py = _python()
    results, skipped = [], []
    t0 = time.time()
    _bench("force_mapping rbf", B.force_mapping, skipped, results, method="rbf")
    _bench("force_mapping idw", B.force_mapping, skipped, results, method="idw")
    _bench("heat_strips native", B.heat_strips, skipped, results)
    _bench("added_mass native", B.added_mass, skipped, results)
    if quick:
        skipped.append({"name": "preCICE / PyChrono / Code_Aster runs", "reason": "quick=1: pass quick=0 to run them"})
    else:
        if _probe("precice", _PRECICE_V)["available"]:
            _bench("heat_strips precice", B.heat_strips, skipped, results, engine="precice", python=py)
        else:
            skipped.append({"name": "heat_strips precice", "reason": _probe("precice", _PRECICE_V).get("error", "pyprecice not installed")})
        if _probe("pychrono", _CHRONO_V)["available"]:
            _bench("chrono_oscillator", B.chrono_oscillator, skipped, results, python=py)
        else:
            skipped.append({"name": "chrono_oscillator", "reason": _probe("pychrono", _CHRONO_V).get("error", "pychrono not installed")})
        from .adapters import elmer
        if elmer.find_elmer():
            _bench("elmer_bar (experimental)", lambda: dict(name="elmer_bar (experimental)", experimental=True, **elmer.selftest()), skipped, results)
        else:
            skipped.append({"name": "elmer_bar (experimental)", "reason": "ElmerSolver / ElmerGrid not installed"})
        sh = _solver_health()
        if sh["available"]:
            _bench("aster_winkler", B.aster_winkler, skipped, results, solver_url=sh["url"], api_key=os.environ.get("CCX_API_KEY", ""))
        else:
            skipped.append({"name": "aster_winkler", "reason": sh.get("error", "solver service not healthy")})
    ok = bool(results) and all(r.get("ok") for r in results if not r.get("experimental"))      # an experimental solver never gates the result
    return {"ok": ok, "results": results, "skipped": skipped, "quick": quick, "seconds": round(time.time() - t0, 1)}


def install(app, ctx=None):
    from fastapi import HTTPException

    @app.get("/coupling-status")
    async def coupling_status():
        return await asyncio.to_thread(status)

    @app.get("/coupling-selftest")
    async def coupling_selftest(quick: bool = True):
        if not _LOCK.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="a coupling self-test is already running")
        try:
            return await asyncio.to_thread(selftest, quick)
        finally:
            _LOCK.release()
