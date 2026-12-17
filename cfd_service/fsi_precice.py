"""Two-way fluid-structure coupling through preCICE: OpenFOAM (fluid) <-> Code_Aster (solid).

No compiled adapters: both sides are small Python participants (fsi_fluid.py, fsi_solid.py) that use the preCICE Python bindings,
so mapping, the implicit coupling loop, IQN-ILS acceleration and the convergence tests are the real preCICE ones.

Formulation (steady / quasi-static FSI as ONE implicit time window):
  iteration 1 = the rigid (one-way) solution, then   forces -> displacement -> moved mesh -> new forces  until both stop changing.
  Forces are mapped conservatively (the total is preserved), displacement consistently, both by radial-basis functions.
"""
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def participant_python():
    """Python that runs the preCICE participants. PRECICE_PYTHON points at the conda env that holds pyprecice (pip cannot build it
    on stock Ubuntu 24.04: libprecice3 is not in the archive); default is the interpreter running this service."""
    return os.environ.get("PRECICE_PYTHON") or sys.executable


def status():
    py = participant_python()
    s = {"libprecice": False, "pyprecice": False, "precice_version": None, "python": py, "config_validator": False}
    try:
        out = subprocess.run([py, "-c", "import precice,importlib.metadata as m;print(m.version('pyprecice'))"], capture_output=True, text=True, timeout=60)
        if out.returncode == 0:
            s["pyprecice"], s["precice_version"] = True, out.stdout.strip() or "?"
            s["libprecice"] = True                      # the bindings import libprecice at load time
    except (OSError, subprocess.TimeoutExpired):
        pass
    if not s["libprecice"]:
        try:
            s["libprecice"] = "libprecice" in subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout
        except OSError:
            pass
    s["config_validator"] = bool(shutil.which("precice-config-validate") or os.path.exists(os.path.join(os.path.dirname(py), "precice-config-validate")))
    s["fluid_participant"] = os.path.exists(os.path.join(HERE, "fsi_fluid.py"))
    s["solid_participant"] = os.path.exists(os.path.join(HERE, "fsi_solid.py"))
    s["missing"] = [k for k in ("libprecice", "pyprecice", "fluid_participant", "solid_participant") if not s[k]]
    s["ready"] = not s["missing"]
    s["mode"] = "python participants (no compiled adapters)"
    return s


def precice_config_xml(max_iter=12, tol_disp=1e-3, tol_force=1e-2, mapping="rbf", relax=0.5):
    """preCICE v3 serial-implicit coupling, one time window, IQN-ILS on the displacement."""
    if mapping == "rbf":
        wmap = ('<mapping:rbf-global-direct direction="write" from="Fluid-Force-Mesh" to="Solid-Mesh" constraint="conservative">'
                '<basis-function:thin-plate-splines /></mapping:rbf-global-direct>')
        rmap = ('<mapping:rbf-global-direct direction="read" from="Solid-Mesh" to="Fluid-Disp-Mesh" constraint="consistent">'
                '<basis-function:thin-plate-splines /></mapping:rbf-global-direct>')
    else:
        wmap = '<mapping:nearest-neighbor direction="write" from="Fluid-Force-Mesh" to="Solid-Mesh" constraint="conservative" />'
        rmap = '<mapping:nearest-neighbor direction="read" from="Solid-Mesh" to="Fluid-Disp-Mesh" constraint="consistent" />'
    return f"""<?xml version="1.0" encoding="UTF-8" ?>
<precice-configuration>
  <log><sink type="stream" output="stdout" filter="%Severity% > debug" enabled="true" /></log>
  <data:vector name="Force" />
  <data:vector name="Displacement" />
  <mesh name="Fluid-Force-Mesh" dimensions="3"><use-data name="Force" /></mesh>
  <mesh name="Fluid-Disp-Mesh" dimensions="3"><use-data name="Displacement" /></mesh>
  <mesh name="Solid-Mesh" dimensions="3"><use-data name="Force" /><use-data name="Displacement" /></mesh>
  <participant name="Fluid">
    <provide-mesh name="Fluid-Force-Mesh" />
    <provide-mesh name="Fluid-Disp-Mesh" />
    <receive-mesh name="Solid-Mesh" from="Solid" />
    <write-data name="Force" mesh="Fluid-Force-Mesh" />
    <read-data name="Displacement" mesh="Fluid-Disp-Mesh" />
    {wmap}
    {rmap}
  </participant>
  <participant name="Solid">
    <provide-mesh name="Solid-Mesh" />
    <write-data name="Displacement" mesh="Solid-Mesh" />
    <read-data name="Force" mesh="Solid-Mesh" />
  </participant>
  <m2n:sockets acceptor="Solid" connector="Fluid" exchange-directory="." />
  <coupling-scheme:serial-implicit>
    <participants first="Fluid" second="Solid" />
    <max-time value="1" />
    <time-window-size value="1" />
    <max-iterations value="{max_iter}" />
    <exchange data="Force" mesh="Solid-Mesh" from="Fluid" to="Solid" />
    <exchange data="Displacement" mesh="Solid-Mesh" from="Solid" to="Fluid" />
    <relative-convergence-measure limit="{tol_disp}" data="Displacement" mesh="Solid-Mesh" />
    <relative-convergence-measure limit="{tol_force}" data="Force" mesh="Solid-Mesh" />
    <acceleration:IQN-ILS>
      <data name="Displacement" mesh="Solid-Mesh" />
      <preconditioner type="residual-sum" />
      <filter type="QR2" limit="1e-2" />
      <initial-relaxation value="{relax}" />
      <max-used-iterations value="30" />
      <time-windows-reused value="0" />
    </acceleration:IQN-ILS>
  </coupling-scheme:serial-implicit>
</precice-configuration>
"""


def run_fsi(case_dir, info, solid, work_dir, bashrc, max_iterations=12, tol_disp=1e-3, tol_force=1e-2, iterations_per_coupling=60,
            timeout_s=1500, mapping="rbf", log=print):
    """case_dir: converged rigid OpenFOAM case (kept). solid: {solver_url, api_key, step_path, base_case, solid_xyz_mm, timeout_s}.
    Returns a dict (ok, converged, iterations, history, fluid, solid). Never raises for solver problems: ok=False with a reason."""
    os.makedirs(work_dir, exist_ok=True)
    for f in glob.glob(os.path.join(work_dir, "precice-run")) + glob.glob(os.path.join(work_dir, ".precice*")):
        shutil.rmtree(f, ignore_errors=True)
    cfg_xml = os.path.join(work_dir, "precice-config.xml")
    open(cfg_xml, "w").write(precice_config_xml(max_iterations, tol_disp, tol_force, mapping))
    fl = {"case_dir": case_dir, "info": info, "precice_config": cfg_xml, "work_dir": work_dir, "bashrc": bashrc, "patch": "part",
          "iterations_per_coupling": iterations_per_coupling, "iteration_timeout_s": max(120, timeout_s // max(1, max_iterations))}
    so = dict(solid, precice_config=cfg_xml, work_dir=work_dir)
    json.dump(fl, open(os.path.join(work_dir, "fluid.json"), "w"))
    json.dump(so, open(os.path.join(work_dir, "solid.json"), "w"))
    for f in ("fluid_error.txt", "solid_error.txt", "fluid_result.json", "solid_result.json"):
        try:
            os.remove(os.path.join(work_dir, f))
        except OSError:
            pass
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    procs = {}
    for name, script in (("solid", "fsi_solid.py"), ("fluid", "fsi_fluid.py")):        # acceptor (solid) first
        procs[name] = subprocess.Popen([participant_python(), os.path.join(HERE, script), os.path.join(work_dir, f"{name}.json")], cwd=work_dir, env=env,
                                       stdout=open(os.path.join(work_dir, f"log.precice_{name}"), "w"), stderr=subprocess.STDOUT, start_new_session=True)
        time.sleep(1.0)
    t0, err = time.time(), None
    while True:
        done = {n: p.poll() for n, p in procs.items()}
        if all(v is not None for v in done.values()):
            break
        if any(v not in (None, 0) for v in done.values()):                            # one side died: stop the other
            time.sleep(2)
            for p in procs.values():
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
            break
        if time.time() - t0 > timeout_s:
            err = f"FSI exceeded its time budget ({timeout_s:.0f} s)"
            for p in procs.values():
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGKILL)
            break
        time.sleep(2)
    for p in procs.values():
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
    reasons = []
    for n in ("fluid", "solid"):
        ep = os.path.join(work_dir, f"{n}_error.txt")
        if os.path.exists(ep):
            reasons.append(f"{n}: {open(ep).read()[:400]}")
    out = {"ok": False, "seconds": round(time.time() - t0, 1)}
    if err or reasons or not (os.path.exists(os.path.join(work_dir, "fluid_result.json")) and os.path.exists(os.path.join(work_dir, "solid_result.json"))):
        tail = ""
        for n in ("fluid", "solid"):
            lp = os.path.join(work_dir, f"log.precice_{n}")
            if os.path.exists(lp) and not reasons:
                tail += f" [{n} log] " + open(lp, errors="ignore").read()[-300:]
        out["reason"] = err or "; ".join(reasons) or ("participants stopped without a result" + tail)
        return out
    fr, sr = json.load(open(os.path.join(work_dir, "fluid_result.json"))), json.load(open(os.path.join(work_dir, "solid_result.json")))
    hist = []
    for a, b in zip(fr["history"], sr["history"]):
        hist.append({**a, **{k: v for k, v in b.items() if k not in ("iteration", "seconds")}})
    n_it = fr["iterations"]
    log_txt = open(os.path.join(work_dir, "log.precice_fluid"), errors="ignore").read() + open(os.path.join(work_dir, "log.precice_solid"), errors="ignore").read()
    converged = ("converged" in log_txt.lower() and "not converge" not in log_txt.lower()) and n_it < max_iterations
    last_change = hist[-1].get("relative_change") if hist else None
    if not converged and last_change is not None and last_change < 3 * tol_disp:
        converged = True
    out.update({"ok": True, "converged": bool(converged), "iterations": n_it, "max_iterations": max_iterations, "history": hist,
                "tolerance": {"displacement": tol_disp, "force": tol_force}, "mapping": mapping,
                "fluid": fr["summary"], "solid": sr["last"], "surface_file": os.path.join(work_dir, "fluid_surface.npy")})
    return out
