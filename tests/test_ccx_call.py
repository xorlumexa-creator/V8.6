"""_ccx_call (main.py) with no solver configured: it must raise RuntimeError, which /cfd-health and /ccx-health turn into 503, not an uncaught
ValueError (HTTP 500).  main.py needs fastapi, so the function is lifted out of the source.  Run: python -m pytest tests/test_ccx_call.py"""
import ast
import json
import os

import pytest

HERE = os.path.dirname(__file__)


def _lift(name, **ns):
    src = open(os.path.join(HERE, "..", "main.py"), encoding="utf-8").read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    env = {"json": json, **ns}
    exec(compile(ast.Module([node], []), "main.py", "exec"), env)
    return env[name]


def test_unset_solver_url_raises_runtimeerror_not_valueerror():
    call = _lift("_ccx_call", CCX_API_KEY="", CCX_SERVICE_URL="", _multipart=None)
    with pytest.raises(RuntimeError, match="solver service unreachable"):
        call("/health", timeout=1)
