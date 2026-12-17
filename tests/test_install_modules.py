"""Install self-check (pure Python, no CAD kernel, no network).

Catches the packaging bug where main.py imports a sibling module that the Docker image never copies - the
endpoints then fail silently with 503 ("modules did not load").
The backend lives at the repo root (flat modules + the `loge` and `coupling` packages); the image copies them into /app.
Run:  python tests/test_install_modules.py   (or python -m pytest tests/test_install_modules.py)
"""
import ast
import glob
import importlib
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = ROOT
sys.path.insert(0, SRC)


def _local_modules():
    """Top-level modules and packages that live at the repo root."""
    mods = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(SRC, "*.py"))}
    mods |= {os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(SRC, "*", "__init__.py"))}
    return mods


def _files_of(name):
    """The source files that make up a module or a package."""
    if os.path.isdir(os.path.join(SRC, name)):
        return sorted(glob.glob(os.path.join(SRC, name, "**", "*.py"), recursive=True))
    return [os.path.join(SRC, name + ".py")]


def _local_imports(path, local):
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found & local


def needed_modules():
    """Every module or package main.py needs, including the ones those modules import in turn."""
    local = _local_modules()
    todo, seen = ["main"], set()
    while todo:
        name = todo.pop()
        for path in _files_of(name):
            for dep in _local_imports(path, local) - {name}:
                if dep not in seen and dep != "main":
                    seen.add(dep)
                    todo.append(dep)
    return seen


def _dockerfile():
    with open(os.path.join(ROOT, "Dockerfile"), encoding="utf-8") as fh:
        return fh.read()


def copied_modules():
    """Module names the Dockerfile's COPY lines bring into /app; None means 'everything' (COPY . ./)."""
    names = set()
    for line in _dockerfile().splitlines():
        parts = line.strip().split()
        if not parts or parts[0].upper() != "COPY":
            continue
        args = [p for p in parts[1:] if not p.startswith("--")]
        for src in args[:-1]:                       # the last argument is the destination
            if os.path.normpath(src) == ".":
                return None
            if src == "*.py":                       # every top-level module
                names |= {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(SRC, "*.py"))}
            elif src.endswith(".py"):
                names.add(os.path.splitext(os.path.basename(src))[0])
            elif os.path.isdir(os.path.join(SRC, src)):   # a package directory such as loge/ or coupling/
                names.add(os.path.basename(os.path.normpath(src)))
    return names


def test_every_module_main_needs_is_copied_into_the_image():
    copied = copied_modules()
    if copied is None:
        return
    missing = sorted(needed_modules() - copied)
    assert not missing, f"Dockerfile does not copy: {missing}"


def test_dockerfile_copies_every_package():
    """`COPY *.py ./` brings the flat modules only; each package directory needs its own COPY line."""
    copied = copied_modules()
    packages = {os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(SRC, "*", "__init__.py"))}
    assert {"loge", "coupling"} <= packages, packages
    assert copied is None or packages <= copied, f"the Dockerfile must COPY these package folders: {sorted(packages - (copied or set()))}"


def test_dockerfile_build_guard_imports_the_design_modules():
    guard = " ".join(l for l in _dockerfile().splitlines() if l.strip().upper().startswith("RUN") and "python -c" in l)
    missing = sorted(m for m in needed_modules() if not re.search(rf"\b{m}\b", guard))
    assert not missing, f"the build-time import guard does not cover: {missing}"


def test_design_modules_import():
    for name in sorted(needed_modules()):
        importlib.import_module(name)


def test_main_has_every_hook_block():
    """apply_hook.py appends the optional endpoint modules to main.py; a main.py without them would silently lose those endpoints."""
    with open(os.path.join(SRC, "apply_hook.py"), encoding="utf-8") as fh:       # apply_hook patches a file when imported: read its marks from the source
        marks = re.findall(r'^[A-Z_]*MARK = "(.*)"$', fh.read(), re.M)
    assert len(marks) >= 3, marks
    with open(os.path.join(SRC, "main.py"), encoding="utf-8") as fh:
        main_src = fh.read()
    missing = [m for m in marks if m not in main_src]
    assert not missing, f"main.py lacks these hook blocks (run: python apply_hook.py main.py): {missing}"


if __name__ == "__main__":
    failed = 0
    for fn_name, fn in sorted(globals().items()):
        if fn_name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", fn_name)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print("FAIL", fn_name, "-", exc)
    sys.exit(1 if failed else 0)
