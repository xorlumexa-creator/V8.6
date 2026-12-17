"""Run a Coupling through real preCICE.

The Coupling object (participants, links, scheme, acceleration, convergence) is translated to a preCICE configuration; every participant
runs in its own process with the preCICE Python bindings (a "runner" around the same adapter class the native engine uses), so a
solver needs NO compiled preCICE adapter.  The first participant of the scheme performs the data mapping (as in fsi_precice.py).
Needs pyprecice in the Python that runs the runners (conda-forge: precice + pyprecice; pip cannot build it on stock Ubuntu 24.04).
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from xml.sax.saxutils import quoteattr

import numpy as np

from .driver import CouplingError

_MAP = {"rbf": "mapping:rbf-global-direct", "nearest": "mapping:nearest-neighbor"}


def _py_for(p, default):
    return getattr(p, "python", None) or default


def build_config(cpl, n_windows, dt, exchange_dir):
    if cpl.scheme == "parallel-explicit" or not cpl.first:
        raise CouplingError("the preCICE engine supports serial-explicit and serial-implicit schemes here")
    F, S = cpl.first, cpl.second
    infos = cpl.infos
    q = quoteattr
    mesh_of = lambda part, name: f"{part}.{name}"
    data_dim, mesh_data = {}, {}
    wr, rd, maps = {F: [], S: []}, {F: [], S: []}, {F: [], S: []}
    exchanges, conv_meshes = [], {}
    for ln in cpl.links:
        if ln.rd != ln.data:
            raise CouplingError(f"link {ln.data}->{ln.rd}: the preCICE engine needs identical data names on both sides")
        if ln.mapping not in _MAP:
            raise CouplingError(f"mapping {ln.mapping!r} has no preCICE equivalent here (use rbf or nearest)")
        src, dst = infos[ln.frm], infos[ln.to]
        m_src, m_dst = mesh_of(ln.frm, src["write"][ln.data]), mesh_of(ln.to, dst["read"][ln.rd])
        data_dim[ln.data] = int(src["dim"][ln.data])
        mesh_data.setdefault(m_src, set()).add(ln.data)
        mesh_data.setdefault(m_dst, set()).add(ln.data)
        wr[ln.frm].append((ln.data, m_src))
        rd[ln.to].append((ln.data, m_dst))
        tag = _MAP[ln.mapping]
        extra = "<basis-function:thin-plate-splines/>" if ln.mapping == "rbf" else ""
        if ln.to == S:                                    # first -> second: exchange on the second's mesh, first maps on write
            maps[F].append(f'<{tag} direction="write" from={q(m_src)} to={q(m_dst)} constraint="{ln.kind}">{extra}</{tag}>')
            exchanges.append((ln.data, m_dst, ln.frm, ln.to))
            conv_meshes[ln.data] = m_dst
        else:                                             # second -> first: exchange on the second's mesh, first maps on read
            maps[F].append(f'<{tag} direction="read" from={q(m_src)} to={q(m_dst)} constraint="{ln.kind}">{extra}</{tag}>')
            exchanges.append((ln.data, m_src, ln.frm, ln.to))
            conv_meshes[ln.data] = m_src
    out = ['<?xml version="1.0" encoding="UTF-8" ?>', "<precice-configuration>", '  <log><sink type="stream" output="stdout" filter="%Severity% > debug" enabled="false"/></log>']
    for d, k in sorted(data_dim.items()):
        out.append(f'  <data:{"scalar" if k == 1 else "vector"} name={q(d)}/>')
    for m in sorted({mesh_of(n, mn) for n, i in infos.items() for mn in i["meshes"]}):
        out.append(f'  <mesh name={q(m)} dimensions="3">' + "".join(f"<use-data name={q(d)}/>" for d in sorted(mesh_data.get(m, []))) + "</mesh>")
    # the second participant's meshes used in exchanges must be received by the first
    recv = sorted({m for (_, m, a, b) in exchanges for m in [m] if m.split(".")[0] == S})
    for name in (F, S):
        out.append(f"  <participant name={q(name)}>")
        for mn in infos[name]["meshes"]:
            out.append(f"    <provide-mesh name={q(mesh_of(name, mn))}/>")
        if name == F:
            for m in recv:
                out.append(f"    <receive-mesh name={q(m)} from={q(S)}/>")
        for d, m in wr[name]:
            out.append(f"    <write-data name={q(d)} mesh={q(m)}/>")
        for d, m in rd[name]:
            out.append(f"    <read-data name={q(d)} mesh={q(m)}/>")
        out += [f"    {x}" for x in maps[name]]
        out.append("  </participant>")
    out.append(f'  <m2n:sockets acceptor={q(F)} connector={q(S)} exchange-directory={q(exchange_dir)}/>')
    kind = "serial-implicit" if cpl.scheme == "serial-implicit" else "serial-explicit"
    out.append(f"  <coupling-scheme:{kind}>")
    out.append(f"    <participants first={q(F)} second={q(S)}/>")
    out.append(f'    <max-time value="{n_windows * dt!r}"/>')
    out.append(f'    <time-window-size value="{dt!r}"/>')
    if kind == "serial-implicit":
        out.append(f'    <max-iterations value="{cpl.max_iterations}"/>')
    for d, m, a, b in exchanges:
        out.append(f"    <exchange data={q(d)} mesh={q(m)} from={q(a)} to={q(b)}/>")
    if kind == "serial-implicit":
        for c in (cpl.convergence or []):
            d = c["data"]
            if c.get("rel") is not None:
                out.append(f'    <relative-convergence-measure limit="{c["rel"]!r}" data={q(d)} mesh={q(conv_meshes[d])}/>')
            if c.get("abs") is not None:
                out.append(f'    <absolute-convergence-measure limit="{c["abs"]!r}" data={q(d)} mesh={q(conv_meshes[d])}/>')
        acc = cpl.acceleration
        acc = ({"type": acc} if isinstance(acc, str) else dict(acc or {}))
        t = str(acc.get("type", "iqn-ils")).lower().replace("_", "-") if acc else "none"
        acc_data = sorted({d for d, _, a, b in exchanges if a == S and b == F})
        dl = "".join(f"<data name={q(d)} mesh={q(conv_meshes[d])}/>" for d in acc_data)
        if t in ("iqn-ils", "iqnils"):
            out.append(f'    <acceleration:IQN-ILS>{dl}<initial-relaxation value="{acc.get("relaxation", 0.1)}"/><max-used-iterations value="{acc.get("max_used_iterations", 30)}"/>'
                       f'<time-windows-reused value="{acc.get("time_windows_reused", 0)}"/><filter type="QR2" limit="{acc.get("filter_limit", 1e-2)}"/></acceleration:IQN-ILS>')
        elif t == "aitken":
            out.append(f'    <acceleration:aitken>{dl}<initial-relaxation value="{acc.get("relaxation", 0.5)}"/></acceleration:aitken>')
        elif t in ("constant", "relaxation"):
            out.append(f'    <acceleration:constant>{dl}<relaxation value="{acc.get("relaxation", 0.5)}"/></acceleration:constant>')
    out.append(f"  </coupling-scheme:{kind}>")
    out.append("</precice-configuration>")
    return "\n".join(out)


def run_precice(cpl, n_windows=1, dt=1.0, python=None, workdir=None, timeout=900.0):
    python = python or os.environ.get("PRECICE_PYTHON") or sys.executable
    work = workdir or tempfile.mkdtemp(prefix="cpl_precice_")
    os.makedirs(work, exist_ok=True)
    t0 = time.time()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    xml_path = os.path.join(work, "precice-config.xml")
    open(xml_path, "w").write(build_config(cpl, int(n_windows), float(dt), os.path.join(work, "m2n")))
    procs, logs = {}, {}
    names = [cpl.first, cpl.second]
    for n in names:
        spec = cpl.participants[n].adapter_spec()
        if spec is None:
            raise CouplingError(f"participant {n} cannot be started in another process (no adapter_spec); define it as an importable class with JSON constructor arguments")
        cfg = {"role": n, "adapter": spec[0], "kwargs": spec[1], "xml": xml_path, "out": os.path.join(work, f"{n}.json")}
        cp = os.path.join(work, f"{n}.cfg.json")
        json.dump(cfg, open(cp, "w"))
        env = dict(os.environ, PYTHONPATH=here + os.pathsep + os.environ.get("PYTHONPATH", ""))
        logs[n] = os.path.join(work, f"{n}.log")
        procs[n] = subprocess.Popen([_py_for(cpl.participants[n], python), "-m", "coupling.precice_runner", cp], cwd=work, env=env,
                                    stdout=open(logs[n], "wb"), stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + timeout
        for n, p in procs.items():
            p.wait(timeout=max(1.0, deadline - time.time()))
    except subprocess.TimeoutExpired:
        for p in procs.values():
            p.kill()
        raise CouplingError(f"preCICE run exceeded {timeout:.0f} s (logs in {work})")
    for n, p in procs.items():
        if p.returncode != 0:
            tail = " | ".join(open(logs[n], errors="ignore").read().strip().splitlines()[-6:])[:600]
            raise CouplingError(f"preCICE participant {n} failed (exit {p.returncode}): {tail}")
    res = {n: json.load(open(os.path.join(work, f"{n}.json"))) for n in names}
    outputs = {n: {d: np.asarray(v, float) for d, v in res[n]["outputs"].items()} for n in names}
    its = res[names[1]]["iterations_per_window"]
    return {"ok": True, "converged": all(i < cpl.max_iterations for i in its) if cpl.scheme == "serial-implicit" else True, "engine": "precice", "scheme": cpl.scheme,
            "windows": [{"window": i, "iterations": k} for i, k in enumerate(its)], "outputs": outputs, "seconds": round(time.time() - t0, 3), "workdir": work}
