"""mcp_server.py - the MCP endpoint Claude connects to.  Needs the `mcp` SDK (requirements.txt); skips without it.
A stub backend stands in for the real one so the tool logic, trimming, polling and auth are tested without any solver."""
import asyncio
import json
import os
import sys

import pytest

pytest.importorskip("mcp")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
import httpx  # noqa: E402
from fastapi import FastAPI, Form, HTTPException, Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mcp_server as M  # noqa: E402

MATS = {"pla_plastic": {"name": "PLA", "yield_strength_mpa": 50, "youngs_modulus_gpa": 3.5, "density": 1.24, "max_service_temp_c": 60},
        "aluminum_6061": {"name": "6061", "yield_strength_mpa": 276, "youngs_modulus_gpa": 68.9, "density": 2.7, "max_service_temp_c": 150}}


def stub_backend():
    app = FastAPI()
    seen, polls = [], {}

    @app.get("/ccx-health")
    def h():
        return {"ok": True, "solver": "code_aster"}

    @app.get("/cfd-health")
    def c():
        raise HTTPException(503, "openfoam missing")

    @app.get("/coupling-status")
    def cs():
        return {"engines": {"native": {"available": True}}}

    @app.post("/generate-from-script-async")
    async def gen(script: str = Form(...), material: str = Form("auto"), force_n: float = Form(1000.0), test_plan_json: str = Form(None)):
        seen.append({"script": script, "material": material, "force_n": force_n, "test_plan_json": test_plan_json})
        return {"job_id": "j1"}

    @app.post("/verify-macro-async")
    async def vm(request: Request):
        seen.append(await request.json())
        return {"job_id": "j2"}

    @app.get("/job/{jid}")
    def job(jid: str):
        polls[jid] = polls.get(jid, 0) + 1
        if jid == "j1":
            return {"status": "running", "elapsed_seconds": 1.0, "message": "Analysis in progress...", "stage": "fem"} if polls[jid] < 3 else {"ok": True, "status": "PASS", "sf": 2.0}
        if jid == "j2":
            return {"ok": True, "generated_stl_base64": "A" * 100000, "report": "x" * 9000, "rows": list(range(500))}
        if jid == "jerr":
            raise HTTPException(500, "solver exploded")
        raise HTTPException(404, "Job not found")

    @app.get("/coupling-selftest")
    def st(quick: str = "1"):
        return {"ok": True, "quick": quick}

    app.state.seen, app.state.polls = seen, polls
    return app


@pytest.fixture()
def server():
    be = stub_backend()
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=be), base_url="http://backend")
    return M.build(MATS, client=client), be


def run(mcp, name, args=None):
    out = asyncio.run(mcp.call_tool(name, args or {}))
    content, structured = out if isinstance(out, tuple) else (out, None)
    return structured if structured is not None else json.loads(content[0].text)


# ------------------------------------------------------------------------------------------------ helpers
def test_trim_drops_blobs_and_shortens():
    t = M.trim({"generated_stl_base64": "A" * 5000, "s": "y" * 9000, "l": list(range(200)), "ok": 1})
    assert t["generated_stl_base64"] == "<5000 chars omitted>" and t["s"].endswith("more chars]") and len(t["l"]) == M.MAX_LIST + 1 and t["ok"] == 1


def test_fit_stays_below_the_cap():
    big = {f"k{i}": "z" * 3000 for i in range(80)}
    out = M.fit(big)
    assert out.get("truncated") and len(json.dumps(out)) < M.MAX_RESULT_CHARS + 2000


# ------------------------------------------------------------------------------------------------ tools
def test_tool_list(server):
    mcp, _ = server
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert names == {"lumexa_status", "list_materials", "analyze_part_script", "generate_design", "verify_macro_part", "get_job", "cancel_job", "run_selftest"}


def test_server_announces_its_icon(server):
    mcp, _ = server
    assert mcp.name == "lumexa" and "Lumexa" in mcp.instructions
    icon = mcp.icons[0]
    assert icon.mimeType == "image/png" and icon.src.startswith("data:image/png;base64,") and icon.sizes == ["128x128"]
    import base64, struct
    raw = base64.b64decode(icon.src.split(",", 1)[1])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", raw[16:24]) == (128, 128)


def test_status_combines_services_and_reports_a_down_one(server):
    r = run(server[0], "lumexa_status")
    assert r["solver_service"]["solver"] == "code_aster" and r["cfd_service"]["ok"] is False and "openfoam" in r["cfd_service"]["error"] and r["coupling"]["engines"]


def test_list_materials(server):
    r = run(server[0], "list_materials")
    assert r["pla_plastic"]["yield_mpa"] == 50 and r["aluminum_6061"]["E_gpa"] == 68.9


def test_analyze_script_posts_the_form_and_returns_a_job(server):
    mcp, be = server
    r = run(mcp, "analyze_part_script", {"script": "result = Box(1,1,1)", "material": "pla_plastic", "force_n": 12, "test_plan_json": '{"tests": []}'})
    assert r["ok"] and r["job_id"] == "j1" and "get_job" in r["next"]
    assert be.state.seen[0] == {"script": "result = Box(1,1,1)", "material": "pla_plastic", "force_n": 12.0, "test_plan_json": '{"tests": []}'}


def test_verify_macro_part_sends_json(server):
    mcp, be = server
    spec = {"macro_name": "m", "parts": [{"part_id": "a", "script": "x"}]}
    assert run(mcp, "verify_macro_part", {"spec": spec})["job_id"] == "j2" and be.state.seen[-1] == spec


def test_get_job_waits_until_complete(server):
    mcp, be = server
    first = run(mcp, "get_job", {"job_id": "j1"})
    assert first["state"] == "running" and first["stage"] == "fem" and "status" not in first
    done = run(mcp, "get_job", {"job_id": "j1", "wait_s": 20})
    assert done["state"] == "complete" and done["result"]["sf"] == 2.0 and be.state.polls["j1"] == 3


def test_get_job_trims_big_results_and_maps_errors(server):
    mcp, _ = server
    big = run(mcp, "get_job", {"job_id": "j2"})["result"]
    assert big["generated_stl_base64"].startswith("<100000") and len(big["rows"]) == M.MAX_LIST + 1
    assert run(mcp, "get_job", {"job_id": "nope"})["state"] == "not_found"
    e = run(mcp, "get_job", {"job_id": "jerr"})
    assert e["state"] == "error" and "solver exploded" in str(e["error"])


def test_selftest_whitelist_and_quick_flag(server):
    mcp, _ = server
    assert run(mcp, "run_selftest", {"which": "coupling", "quick": False}) == {"ok": True, "quick": "0"}
    bad = run(mcp, "run_selftest", {"which": "rm -rf"})
    assert bad["ok"] is False and "unknown selftest" in bad["error"]


def test_unreachable_backend_is_reported_not_raised():
    dead = httpx.AsyncClient(base_url="http://127.0.0.1:9", timeout=2)
    r = run(M.build(MATS, client=dead), "lumexa_status")
    assert r["solver_service"]["ok"] is False and "unreachable" in r["solver_service"]["error"]


# ------------------------------------------------------------------------------------------------ HTTP endpoint, auth, lifespan
HDR = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}}


def _app(monkeypatch, token="s3cret", **env):
    for k in ("MCP_API_KEY", "MCP_ALLOW_NO_AUTH", "MCP_ALLOWED_HOSTS"):
        monkeypatch.delenv(k, raising=False)
    if token:
        monkeypatch.setenv("MCP_API_KEY", token)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    app = FastAPI()
    return app, M.install(app, {"MATERIALS": MATS})


def test_endpoint_requires_the_token(monkeypatch):
    app, mounted = _app(monkeypatch)
    assert mounted
    with TestClient(app) as c:
        assert c.post("/mcp", headers=HDR, json=INIT).status_code == 401
        assert c.post("/mcp", headers=dict(HDR, authorization="Bearer wrong"), json=INIT).status_code == 401
        assert c.post("/mcp", headers=dict(HDR, authorization="Bearer s3cret"), json=INIT).status_code == 200
        assert c.post("/mcp", headers=dict(HDR, **{"x-api-key": "s3cret"}), json=INIT).status_code == 200
        assert c.post("/mcp?key=s3cret", headers=HDR, json=INIT).status_code == 401            # never accepted in the URL
        r = c.post("/mcp", headers=HDR, json=INIT)
        assert "s3cret" not in r.text and r.headers.get("www-authenticate", "").startswith("Bearer")


def test_endpoint_lists_and_calls_tools_over_http(monkeypatch):
    app, _ = _app(monkeypatch)
    h = dict(HDR, authorization="Bearer s3cret")
    with TestClient(app) as c:
        tools = c.post("/mcp", headers=h, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).json()["result"]["tools"]
        assert {t["name"] for t in tools} >= {"verify_macro_part", "get_job", "analyze_part_script"}
        sch = next(t for t in tools if t["name"] == "analyze_part_script")["inputSchema"]
        assert sch["required"] == ["script"] and sch["properties"]["force_n"]["type"] == "number"
        r = c.post("/mcp", headers=h, json={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_materials", "arguments": {}}}).json()["result"]
        assert json.loads(r["content"][0]["text"])["pla_plastic"]["yield_mpa"] == 50 and not r.get("isError")


def test_stateless_server_survives_repeated_sessions(monkeypatch):
    app, _ = _app(monkeypatch)
    h = dict(HDR, authorization="Bearer s3cret")
    with TestClient(app) as c:
        for i in range(3):                                      # a restarted tunnel / Actions runner loses sessions: nothing may depend on one
            assert c.post("/mcp", headers=h, json=dict(INIT, id=10 + i)).status_code == 200
            assert c.post("/mcp", headers=h, json={"jsonrpc": "2.0", "id": 20 + i, "method": "tools/list"}).status_code == 200


def test_refuses_to_mount_without_a_token_unless_explicitly_allowed(monkeypatch):
    app, mounted = _app(monkeypatch, token=None)
    assert mounted is False and not any(getattr(r, "path", "") == "/mcp" for r in app.router.routes)
    app, mounted = _app(monkeypatch, token=None, MCP_ALLOW_NO_AUTH="1")
    assert mounted
    with TestClient(app) as c:
        assert c.post("/mcp", headers=HDR, json=INIT).status_code == 200


def test_works_behind_a_tunnel_host_name(monkeypatch):
    app, _ = _app(monkeypatch)
    with TestClient(app, base_url="https://random-words.trycloudflare.com") as c:
        assert c.post("/mcp", headers=dict(HDR, authorization="Bearer s3cret"), json=INIT).status_code == 200


# ------------------------------------------------------------------------------------------------ end to end through the real MCP client (needs a running stack)
LIVE = os.environ.get("LUMEXA_BACKEND_URL", "").rstrip("/")
TOKEN = os.environ.get("MCP_API_KEY", "")


@pytest.mark.skipif(not (LIVE and TOKEN), reason="set LUMEXA_BACKEND_URL and MCP_API_KEY to a running backend started with the same MCP_API_KEY")
def test_e2e_micro_part_verification_through_mcp():
    import macro_verify as MV
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    async def go():
        async with streamablehttp_client(LIVE + "/mcp", headers={"Authorization": f"Bearer {TOKEN}"}) as (r, w, _):
            async with ClientSession(r, w) as s:
                await s.initialize()
                spec = MV.selftest_spec()
                spec["parts"] = [p for p in spec["parts"] if p["part_id"] in ("block", "tab")]
                job = json.loads((await s.call_tool("verify_macro_part", {"spec": spec})).content[0].text)
                for _ in range(40):
                    g = json.loads((await s.call_tool("get_job", {"job_id": job["job_id"], "wait_s": 45})).content[0].text)
                    if g["state"] != "running":
                        return g
        raise AssertionError("job did not finish")

    g = asyncio.run(go())
    assert g["state"] == "complete" and g["result"]["verdict"] == "FAIL"
    st = {p["part_id"]: (p["status"], p["solvers"]) for p in g["result"]["parts"]}
    assert st == {"block": ("PASS", ["code_aster"]), "tab": ("FAIL", ["code_aster"])}
