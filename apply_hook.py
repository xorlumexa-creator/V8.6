#!/usr/bin/env python3
"""Adds the Lumexa endpoints to main.py. Idempotent: each block is added once, so it is safe to run after upgrades.
Usage:  python apply_hook.py path/to/main.py
  block 1  CFD refinement endpoints   (cfd_refine.py)  /cfd-analyze-async, /cfd-health, /cfd-selftest
  block 2  design chat endpoints      (design_chat.py) /design-region, /design-chat-async, /design-diff, /design-chat-selftest
Both are appended at the very end of main.py, after every helper they need has been defined, and never stop the backend from starting."""
import sys

CFD_MARK = "# --- Lumexa CFD refinement endpoints (cfd_refine.py) ---"
CFD_BLOCK = f'''

{CFD_MARK}
try:
    import cfd_refine as _cfd_refine
    _cfd_refine.install(app, dict(
        JOB_STORE=JOB_STORE, execute=execute_cad_script_safely, write_step=_b3d_write_step, write_stl=_b3d_write_stl,
        ccx_call=_ccx_call, multipart=_multipart, MATERIALS=MATERIALS, TP=TP, sanitize=_sanitize_response,
        max_jobs=MAX_CONCURRENT_JOBS, job_id_var=_JOB_ID, progress=_job_progress, ccx_timeout=CCX_TIMEOUT_S))
except Exception as _e:          # never take the whole backend down because of the optional CFD module
    print("CFD endpoints not loaded:", repr(_e))
'''

DC_MARK = "# --- Lumexa design chat endpoints (design_chat.py) ---"
DC_BLOCK = f'''

{DC_MARK}
try:
    import design_chat as _design_chat
    _design_chat.install(app, dict(
        JOB_STORE=JOB_STORE, execute=execute_cad_script_safely, write_step=_b3d_write_step, write_stl=_b3d_write_stl,
        ccx_call=_ccx_call, multipart=_multipart, MATERIALS=MATERIALS, TP=TP, sanitize=_sanitize_response,
        max_jobs=MAX_CONCURRENT_JOBS, job_id_var=_JOB_ID, progress=_job_progress, ccx_timeout=CCX_TIMEOUT_S,
        llm_script=gemini_generate_script, llm_text=_llm_text, mesh=mesh_from_cad_object, analysis_fn=run_analysis_v8,
        quality=evaluate_design_quality, rename=_rename_result_var))
except Exception as _e:
    print("design chat endpoints not loaded:", repr(_e))
'''

path = sys.argv[1] if len(sys.argv) > 1 else "main.py"
src = open(path, encoding="utf-8").read()
added = []
for mark, block, name in ((CFD_MARK, CFD_BLOCK, "CFD endpoints"), (DC_MARK, DC_BLOCK, "design chat endpoints")):
    if mark in src:
        print(f"{name}: already applied")
    else:
        src += block
        added.append(name)
if added:
    open(path, "w", encoding="utf-8").write(src)
    print("appended to", path + ":", ", ".join(added))
