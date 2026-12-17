"""MCP server: lets Claude (or any MCP client) drive this backend.  Mounted on the SAME FastAPI app at  POST/GET /mcp  (Streamable HTTP, stateless),
so the one public URL / tunnel that serves the API also serves the connector.

Tools (long work is an async job: start it, then poll get_job):
  lumexa_status       backend + solver service + coupling status in one call
  list_materials       the material keys the solvers know (use these exact keys)
  analyze_part_script  build123d script -> geometry checks -> FEM (Code_Aster) -> quality gate        -> job
  generate_design      prompt -> LLM design -> validate -> refine loop                                 -> job
  verify_macro_part    a macro part's micro parts, each tested by the solver, rolled up               -> job
  get_job / cancel_job poll or stop a job (get_job can wait up to 50 s)
  run_selftest         known-answer self-tests of the solver chain

Security: a bearer token is REQUIRED (MCP_API_KEY; sent as `Authorization: Bearer ...` or `x-api-key`).  Without it the server does not start
unless MCP_ALLOW_NO_AUTH=1 (private tunnels / local use only).  Tokens are never accepted in the URL.
The tools call the backend over loopback HTTP (MCP_BACKEND_URL, default http://127.0.0.1:$PORT or :8001), i.e. through exactly the code paths the
frontend uses; nothing here re-implements the pipeline.
"""
import asyncio
import hmac
import json
import os
import time
from contextlib import asynccontextmanager

import httpx

import brand

MAX_RESULT_CHARS = 40000
MAX_STR = 4000
MAX_LIST = 60
SELFTESTS = {"ccx": "/ccx-selftest", "macro": "/verify-macro-selftest", "coupling": "/coupling-selftest", "cfd": "/cfd-selftest", "organic": "/organic-selftest",
             "test_plan": "/test-plan-selftest", "cad": "/cad-selftest"}

INSTRUCTIONS = (
    "Lumexa engineering backend: generates and verifies mechanical parts with real FEM (Code_Aster), CFD (OpenFOAM/SU2) and a solver coupling layer. "
    "Units: mm, N, MPa, deg C. Long work returns a job_id: call get_job(job_id, wait_s=45) repeatedly until state is complete or error. "
    "Use exact material keys from list_materials (an unknown material is reported, never silently replaced). "
    "A part counts as verified only when its record says real_solver=true; plan_source=default-assumed means the load case was ASSUMED, not given."
)


# ------------------------------------------------------------------------------------------------ helpers
def trim(o, depth=0):
    """Make a backend result fit a tool reply: drop embedded binary blobs, shorten long strings and lists, say what was cut."""
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if isinstance(k, str) and (k.endswith("_base64") or k.endswith("_b64") or k == "stl_base64"):
                out[k] = f"<{len(v) if hasattr(v, '__len__') else '?'} chars omitted>"
            else:
                out[k] = trim(v, depth + 1)
        return out
    if isinstance(o, (list, tuple)):
        items = [trim(x, depth + 1) for x in o[:MAX_LIST]]
        if len(o) > MAX_LIST:
            items.append(f"... {len(o) - MAX_LIST} more items")
        return items
    if isinstance(o, str) and len(o) > MAX_STR:
        return o[:MAX_STR] + f"... [{len(o) - MAX_STR} more chars]"
    return o


def fit(o):
    """JSON-safe dict whose serialized size stays below MAX_RESULT_CHARS."""
    t = trim(o)
    s = json.dumps(t, default=str)
    if len(s) <= MAX_RESULT_CHARS:
        return json.loads(s)
    keys = list(t) if isinstance(t, dict) else None
    return {"truncated": True, "chars": len(s), "top_level_keys": keys, "head": s[:MAX_RESULT_CHARS // 2]}


def _base_url():
    return (os.environ.get("MCP_BACKEND_URL") or f"http://127.0.0.1:{os.environ.get('PORT', '8001')}").rstrip("/")


class _Auth:
    """Pure-ASGI bearer-token gate in front of the MCP endpoint (constant-time compare)."""

    def __init__(self, app, token):
        self.app, self.token = app, (token or "").encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not self.token:
            return await self.app(scope, receive, send)
        h = {k.lower(): v for k, v in scope.get("headers", [])}
        got = h.get(b"x-api-key", b"")
        auth = h.get(b"authorization", b"")
        if auth[:7].lower() == b"bearer ":
            got = auth[7:].strip()
        if got and hmac.compare_digest(got, self.token):
            return await self.app(scope, receive, send)
        body = b'{"error":"unauthorized"}'
        await send({"type": "http.response.start", "status": 401, "headers": [(b"content-type", b"application/json"), (b"www-authenticate", b'Bearer realm="lumexa"'),
                                                                               (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


# ------------------------------------------------------------------------------------------------ the server
def build(materials=None, client=None):
    """-> FastMCP with all tools registered.  `client` (httpx.AsyncClient-like) is injectable for tests."""
    from mcp.server.fastmcp import FastMCP
    from mcp.types import Icon
    from mcp.server.transport_security import TransportSecuritySettings

    allowed = [h.strip() for h in os.environ.get("MCP_ALLOWED_HOSTS", "").split(",") if h.strip()]
    # DNS-rebinding protection guards unauthenticated localhost servers; with a bearer token (always set in production) the Host header is irrelevant
    # and tunnels (trycloudflare.com, onrender.com, ...) present their own host name, so it is off unless MCP_ALLOWED_HOSTS lists the hosts.
    sec = TransportSecuritySettings(enable_dns_rebinding_protection=bool(allowed), allowed_hosts=allowed, allowed_origins=[f"https://{h}" for h in allowed] if allowed else [])
    mcp = FastMCP("lumexa", instructions=INSTRUCTIONS, icons=[Icon(src=brand.ICON_128_DATA_URI, mimeType="image/png", sizes=["128x128"])], stateless_http=True, json_response=True, streamable_http_path="/mcp", transport_security=sec)
    http = client or httpx.AsyncClient(base_url=_base_url(), timeout=httpx.Timeout(900.0, connect=5.0))

    async def call(method, path, **kw):
        try:
            r = await http.request(method, path, **kw)
        except httpx.HTTPError as e:
            return {"ok": False, "http_status": None, "error": f"backend unreachable at {_base_url()}: {type(e).__name__}: {e}"}
        try:
            body = r.json()
        except Exception:
            body = {"text": r.text[:2000]}
        if r.status_code >= 400:
            detail = body.get("detail", body) if isinstance(body, dict) else body
            return {"ok": False, "http_status": r.status_code, "error": detail}
        return {"ok": True, "http_status": r.status_code, "body": body}

    async def start_job(path, **kw):
        r = await call("POST", path, **kw)
        if not r["ok"]:
            return r
        b = r["body"]
        return {"ok": True, "job_id": b.get("job_id"), "next": "call get_job(job_id, wait_s=45) until state is complete or error", "detail": fit(b)}

    @mcp.tool()
    async def lumexa_status() -> dict:
        """Health of the backend, the Code_Aster solver service, the CFD service and the coupling layer (engines / adapters available). Call this first."""
        ccx, cfd, cpl = await asyncio.gather(call("GET", "/ccx-health"), call("GET", "/cfd-health"), call("GET", "/coupling-status"))
        pick = lambda r: (r["body"] if r["ok"] else {"ok": False, "error": r["error"]})   # noqa: E731
        return fit({"solver_service": pick(ccx), "cfd_service": pick(cfd), "coupling": pick(cpl)})

    @mcp.tool()
    async def list_materials() -> dict:
        """Material keys known to the solvers with yield strength (MPa), Young's modulus (GPa), density (g/cm3) and max service temperature (C)."""
        m = materials or {}
        return {k: {"name": v.get("name"), "yield_mpa": v.get("yield_strength_mpa"), "E_gpa": v.get("youngs_modulus_gpa"), "density": v.get("density"),
                    "max_service_temp_c": v.get("max_service_temp_c")} for k, v in m.items()} or {"error": "materials table not available"}

    @mcp.tool()
    async def analyze_part_script(script: str, material: str = "auto", force_n: float = 1000.0, force_dir: str = "z", part_name: str = "", min_safety_factor: float = 1.0,
                                  test_plan_json: str = "", required_tests: str = "", operating_temp_c: float = 25.0) -> dict:
        """Run a build123d script (must assign the final solid to `result`) through geometry checks, meshing, FEM and the quality gate. Returns a job_id.
        With test_plan_json (the test-plan format: tests with constraints/loads/criteria on selected faces) the tests run as real Code_Aster FEM on exactly those faces;
        without one only the generic analytical estimate runs (required_tests_status GENERIC) - use verify_macro_part to get a solver-run default load case.
        material: a key from list_materials or 'auto'. force_dir: x|y|z|-x|-y|-z. required_tests: comma list of static_stress,buckling,thermal_stress."""
        form = {"script": script, "material": material, "force_n": str(force_n), "force_dir": force_dir, "min_safety_factor": str(min_safety_factor),
                "operating_temp_c": str(operating_temp_c)}
        for k, v in (("part_name", part_name), ("test_plan_json", test_plan_json), ("required_tests", required_tests)):
            if v:
                form[k] = v
        return await start_job("/generate-from-script-async", data=form)

    @mcp.tool()
    async def generate_design(prompt: str, material: str = "auto", force_n: float = 1000.0, force_dir: str = "z", max_iterations: int = 6, min_safety_factor: float = 1.0,
                              use_test_plan: bool = True, required_tests: str = "") -> dict:
        """Describe a part in words; the backend writes the CAD script with its LLM, validates it, runs FEM and refines until the quality gate passes (or max_iterations).
        Returns a job_id. Needs the backend's LLM provider key to be configured."""
        form = {"prompt": prompt, "material": material, "force_n": str(force_n), "force_dir": force_dir, "max_iterations": str(max_iterations),
                "min_safety_factor": str(min_safety_factor), "use_test_plan": "true" if use_test_plan else "false"}
        if required_tests:
            form["required_tests"] = required_tests
        return await start_job("/generate-validate-refine-async", data=form)

    @mcp.tool()
    async def verify_macro_part(spec: dict) -> dict:
        """Verify a macro part by testing EVERY micro part with the solver and rolling the results up. spec = {macro_name, thresholds?, policy?, parts: [...]}.
        Each part: {part_id, part_name, script (build123d, assigns `result`), material (free text like 'PLA' or a key), force_n, force_dir, test_plan? (else a default clamped-end
        load case is ASSUMED and flagged), required_tests?, manufacturing_method?, housed_components?}. Purchased parts: {datasheet_rating:{max_force_n:..}}.
        Each part ends PASS / FAIL / ERROR / NOT_TESTED / NOT_TESTABLE; the macro verdict is FAIL, INCOMPLETE or PASS. Returns a job_id."""
        return await start_job("/verify-macro-async", json=spec)

    @mcp.tool()
    async def get_job(job_id: str, wait_s: int = 0) -> dict:
        """Poll a job. state: running | complete | error | not_found. wait_s (0-50) waits for completion before answering. Big binary fields are omitted."""
        deadline = time.time() + max(0, min(int(wait_s), 50))
        while True:
            r = await call("GET", f"/job/{job_id}")
            if not r["ok"]:
                if r["http_status"] == 404:
                    return {"state": "not_found", "job_id": job_id}
                return {"state": "error", "job_id": job_id, "http_status": r["http_status"], "error": fit({"e": r["error"]})["e"]}
            b = r["body"]
            if isinstance(b, dict) and b.get("status") == "running" and "elapsed_seconds" in b:
                if time.time() >= deadline:
                    return {"state": "running", "job_id": job_id, **{k: v for k, v in b.items() if k != "status"}}
                await asyncio.sleep(1.5)
                continue
            return {"state": "complete", "job_id": job_id, "result": fit(b)}

    @mcp.tool()
    async def cancel_job(job_id: str) -> dict:
        """Ask a running job to stop."""
        r = await call("POST", f"/job/{job_id}/cancel")
        return fit(r["body"]) if r["ok"] else r

    @mcp.tool()
    async def run_selftest(which: str = "ccx", quick: bool = True) -> dict:
        """Known-answer self-tests. which: ccx (cantilever/buckling/thermal vs theory on Code_Aster), macro (micro-part verification), coupling (solver coupling layer;
        quick=false also runs preCICE, PyChrono, Code_Aster), cfd, organic, test_plan, cad."""
        path = SELFTESTS.get(which)
        if not path:
            return {"ok": False, "error": f"unknown selftest {which!r}; choose one of {sorted(SELFTESTS)}"}
        params = {"quick": "1" if quick else "0"} if which == "coupling" else None
        r = await call("GET", path, params=params)
        return fit(r["body"]) if r["ok"] else r

    mcp._lumexa_http = http
    return mcp


def install(app, ctx=None):
    """Mount the MCP endpoint on `app` at /mcp.  Returns True when mounted."""
    token = os.environ.get("MCP_API_KEY", "").strip()
    if not token and os.environ.get("MCP_ALLOW_NO_AUTH") != "1":
        print("MCP server disabled: set MCP_API_KEY (or MCP_ALLOW_NO_AUTH=1 for a private tunnel)")
        return False
    from starlette.routing import Route
    mcp = build((ctx or {}).get("MATERIALS"))
    sub = mcp.streamable_http_app()
    route = next(r for r in sub.routes if getattr(r, "path", None) == "/mcp")
    app.router.routes.append(Route("/mcp", endpoint=_Auth(route.app, token)))
    orig = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(a):
        async with orig(a):
            async with mcp.session_manager.run():
                try:
                    yield
                finally:
                    await mcp._lumexa_http.aclose()

    app.router.lifespan_context = lifespan
    print("MCP server mounted at /mcp" + (" (bearer token required)" if token else " (NO AUTH)"))
    return True
