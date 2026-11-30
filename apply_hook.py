#!/usr/bin/env python3
"""Adds the CFD endpoints to main.py (idempotent). Usage:  python apply_hook.py path/to/main.py
Appends one block at the very end of main.py, after every helper it needs has been defined."""
import sys

MARK = "# --- Lumexa CFD refinement endpoints (cfd_refine.py) ---"
BLOCK = f'''

{MARK}
try:
    import cfd_refine as _cfd_refine
    _cfd_refine.install(app, dict(
        JOB_STORE=JOB_STORE, execute=execute_cad_script_safely, write_step=_b3d_write_step, write_stl=_b3d_write_stl,
        ccx_call=_ccx_call, multipart=_multipart, MATERIALS=MATERIALS, TP=TP, sanitize=_sanitize_response,
        max_jobs=MAX_CONCURRENT_JOBS, job_id_var=_JOB_ID, progress=_job_progress, ccx_timeout=CCX_TIMEOUT_S))
except Exception as _e:          # never take the whole backend down because of the optional CFD module
    print("CFD endpoints not loaded:", repr(_e))
'''

path = sys.argv[1] if len(sys.argv) > 1 else "main.py"
src = open(path, encoding="utf-8").read()
if MARK in src:
    print("already applied")
else:
    open(path, "a", encoding="utf-8").write(BLOCK)
    print("hook appended to", path)
