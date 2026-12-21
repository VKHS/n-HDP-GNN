"""Shared test set-up: name the installed versions in the report's header, and stop at once, with the reason, when the
installed PyTorch cannot import PyTorch Geometric, instead of letting most tests fail one by one with the same error.
"""
import re
from importlib import metadata

import pytest

PACKAGES = ("numpy", "scipy", "torch", "torch_geometric")


def _version(name: str):
    for dist in (name, name.replace("_", "-")):
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue
    return None


VERSIONS = {name: _version(name) for name in PACKAGES}


def _torch_too_new_for_pyg() -> str | None:
    """The import error when torch >= 2.16 and PyTorch Geometric cannot be imported with it, else None."""
    torch, pyg = VERSIONS.get("torch"), VERSIONS.get("torch_geometric")
    m = re.match(r"(\d+)\.(\d+)", torch or "")
    if not pyg or not m or (int(m.group(1)), int(m.group(2))) < (2, 16):
        return None
    try:
        import torch_geometric  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - reported below, with the remedy
        return f"{type(exc).__name__}: {exc}"
    return None


def pytest_report_header(config):
    return "versions: " + ", ".join(f"{k} {v or 'not installed'}" for k, v in VERSIONS.items())


def pytest_sessionstart(session):
    err = _torch_too_new_for_pyg()
    if err:
        pytest.exit(f"torch {VERSIONS['torch']} cannot import PyTorch Geometric {VERSIONS['torch_geometric']} "
                    f"({err}). PyTorch 2.16 removed torch.jit.script, which PyTorch Geometric 2.8.1 calls when it is "
                    "imported: install torch<2.16 (README, Install), for example "
                    "pip install 'torch<2.16' --index-url https://download.pytorch.org/whl/cpu", returncode=4)
