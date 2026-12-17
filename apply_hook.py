#!/usr/bin/env python3
"""Adds the Lumexa endpoints to main.py. Idempotent: each block is added once, so it is safe to run after upgrades.
Usage:  python apply_hook.py path/to/main.py
  block 1  CFD refinement endpoints   (cfd_refine.py)  /cfd-analyze-async, /cfd-health, /cfd-selftest
  block 2  design chat endpoints      (design_chat.py) /design-region, /design-chat-async, /design-diff, /design-chat-selftest
  block 3  organic geometry (LOGE)    (loge/api.py)    /organic-generate-async, /organic-build-async, /organic-edit-async, /organic-grow, /organic-selftest
  block 4  macro-part verification    (macro_verify.py) /verify-macro-async, /verify-macro-selftest   (every micro part solver-tested, rolled up)
  block 5  solver coupling layer       (coupling/api.py) /coupling-status, /coupling-selftest
  block 6  MCP server for Claude       (mcp_server.py)   /mcp  (Streamable HTTP, bearer token MCP_API_KEY required)
All are appended at the very end of main.py, after every helper they need has been defined, and never stop the backend from starting."""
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

LOGE_MARK = "# --- Lumexa organic geometry endpoints (loge/api.py) ---"
LOGE_BLOCK = f'''

{LOGE_MARK}
try:
    import loge.api as _loge_api
    _loge_api.install(app, dict(
        JOB_STORE=JOB_STORE, MATERIALS=MATERIALS, sanitize=_sanitize_response, max_jobs=MAX_CONCURRENT_JOBS,
        job_id_var=_JOB_ID, progress=_job_progress, multipart=_multipart, llm_text=_llm_text))
except Exception as _e:          # the organic engine is optional: a missing geometry library must not stop the backend
    print("organic geometry endpoints not loaded:", repr(_e))
'''

MV_MARK = "# --- Lumexa macro-part verification endpoints (macro_verify.py) ---"
MV_BLOCK = f'''

{MV_MARK}
try:
    import macro_verify as _macro_verify
    _macro_verify.install(app, dict(
        JOB_STORE=JOB_STORE, sanitize=_sanitize_response, max_jobs=MAX_CONCURRENT_JOBS, job_id_var=_JOB_ID, progress=_job_progress,
        run_user_script_analysis=run_user_script_analysis, parse_required_tests=parse_required_tests,
        run_plan_tests=run_plan_tests, execute_cad_script=execute_cad_script_safely, materials=MATERIALS))
except Exception as _e:          # optional module: never stop the backend from starting
    print("macro verification endpoints not loaded:", repr(_e))
'''

CPL_MARK = "# --- Lumexa solver coupling endpoints (coupling/api.py) ---"
CPL_BLOCK = f'''

{CPL_MARK}
try:
    import coupling.api as _coupling_api
    _coupling_api.install(app, dict())
except Exception as _e:          # optional module: never stop the backend from starting
    print("coupling endpoints not loaded:", repr(_e))
'''

MCP_MARK = "# --- Lumexa MCP server for the Claude connector (mcp_server.py) ---"
MCP_BLOCK = f'''

{MCP_MARK}
try:
    import mcp_server as _mcp_server
    _mcp_server.install(app, dict(MATERIALS=MATERIALS))
except Exception as _e:          # optional: needs the `mcp` package and MCP_API_KEY; never stop the backend from starting
    print("MCP server not loaded:", repr(_e))
'''

path = sys.argv[1] if len(sys.argv) > 1 else "main.py"
src = open(path, encoding="utf-8").read()
added = []
for mark, block, name in ((CFD_MARK, CFD_BLOCK, "CFD endpoints"), (DC_MARK, DC_BLOCK, "design chat endpoints"),
                          (LOGE_MARK, LOGE_BLOCK, "organic geometry endpoints"),
                          (MV_MARK, MV_BLOCK, "macro verification endpoints"),
                          (CPL_MARK, CPL_BLOCK, "coupling endpoints"),
                          (MCP_MARK, MCP_BLOCK, "MCP server")):
    if mark in src:
        print(f"{name}: already applied")
    else:
        src += block
        added.append(name)
if added:
    open(path, "w", encoding="utf-8").write(src)
    print("appended to", path + ":", ", ".join(added))
