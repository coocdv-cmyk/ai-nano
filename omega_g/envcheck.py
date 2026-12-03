"""Machine readiness report for EXP-O (run on every machine before any measurement).

The most important check is ``verifier_interpreter``: OMEGA-NANO runs pytest in a sanitised subprocess with
``PYTHONNOUSERSITE=1``. On an interpreter whose pytest lives in the user site (typical for Microsoft Store Python),
every verifier call then fails with ``No module named pytest`` and is recorded as ``failed=999`` — which looks like a
model failure but is an environment failure (EXP-O-PLAN §3.2-P1). The fix is a project virtualenv.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

LLAMA_BINARIES = ("llama-server", "llama-cli", "llama-quantize", "llama-imatrix", "llama-bench")
PACKAGES = ("pytest", "numpy", "sympy", "mpmath", "numba", "torch")


def _memory_bytes() -> tuple[int | None, int | None]:
    """(total, available) physical memory in bytes, or (None, None) when unknown."""
    if sys.platform == "win32":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return int(st.ullTotalPhys), int(st.ullAvailPhys)
        return None, None
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            info[key] = int(rest.split()[0]) * 1024
        return info.get("MemTotal"), info.get("MemAvailable")
    except (OSError, ValueError, IndexError):
        return None, None


def verifier_interpreter() -> dict:
    """Can the hermetic verifier subprocess import pytest?"""
    try:
        from omega_nano.brain.repair import _safe_env
        env = _safe_env()
    except Exception as exc:  # noqa: BLE001 - report, do not crash the doctor
        return {"ok": False, "detail": f"cannot import omega_nano verifier env: {exc}"}
    # Run from a throwaway directory: the sanitised env has no SystemDrive on Windows, so the OS may create a literal
    # "%SystemDrive%/ProgramData/..." cache tree in the current directory (EXP-O-PLAN §3.2-P12).
    try:
        with tempfile.TemporaryDirectory(prefix="omega-doctor-") as tmp:
            proc = subprocess.run([sys.executable, "-m", "pytest", "--version"], capture_output=True,
                                  stdin=subprocess.DEVNULL, timeout=60, env=env, cwd=tmp)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "detail": str(exc)}
    text = (proc.stdout + proc.stderr).decode("utf-8", errors="replace").strip()
    return {"ok": proc.returncode == 0, "detail": text.splitlines()[-1] if text else f"exit {proc.returncode}"}


def report() -> dict:
    total, avail = _memory_bytes()
    disk = shutil.disk_usage(Path.cwd())
    verifier = verifier_interpreter()
    pkgs = {p: importlib.util.find_spec(p) is not None for p in PACKAGES}
    llama = {b: shutil.which(b) for b in LLAMA_BINARIES}
    store_python = "WindowsApps" in sys.executable
    blockers, hints = [], []
    if not verifier["ok"]:
        blockers.append("verifier subprocess cannot run pytest (every verifier result would be 999)")
        hints.append("python -m venv .venv && .venv/Scripts/python -m pip install -e \".[fast,brain,dev]\" "
                     "(Linux/macOS: .venv/bin/python)")
    if not pkgs["sympy"] or not pkgs["mpmath"]:
        blockers.append("sympy/mpmath missing (MathVerifier unavailable)")
    if total is not None and total < 7 * 1024 ** 3:
        hints.append("less than 7 GB RAM: use Gemma 4 E2B at Q4 or lower with an 4K-8K context")
    if not any(llama.values()):
        hints.append("llama.cpp binaries not on PATH (needed from O1 onward)")
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "store_python": store_python,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": round(total / 1024 ** 3, 2) if total else None,
        "ram_available_gb": round(avail / 1024 ** 3, 2) if avail else None,
        "disk_free_gb": round(disk.free / 1024 ** 3, 1),
        "verifier_interpreter": verifier,
        "packages": pkgs,
        "llama_cpp": llama,
        "blockers": blockers,
        "hints": hints,
        "ready_for_O0_gate": not blockers,
    }
