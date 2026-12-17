"""HTTP client for the Code_Aster analysis service (stdlib only, so the service process can use it without the preCICE bindings)."""
import json
import urllib.error
import urllib.request
import uuid


def post_solve(url, key, step_path, case, timeout):
    b = uuid.uuid4().hex
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="case_file"; filename="case.json"\r\nContent-Type: application/json\r\n\r\n'.encode(), json.dumps(case).encode(), b"\r\n",
             f'--{b}\r\nContent-Disposition: form-data; name="step"; filename="part.step"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode(),
             open(step_path, "rb").read(), f"\r\n--{b}--\r\n".encode()]
    req = urllib.request.Request(url.rstrip("/") + "/solve", data=b"".join(parts),
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}", "X-API-KEY": key or ""})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"solver service HTTP {e.code}: {e.read().decode(errors='ignore')[:300]}")
