"""O1-4 full Tier S baseline runner (tools=off, verify=off, k=1).

Starts llama-server with --reasoning off, runs omega_g.tier-s over LEDGER and PHYS with n_predict=256,
and writes one results.json with machine, model hashes, commands and Wilson intervals.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EXP = Path(__file__).resolve().parent
SERVER = ROOT / "artifacts/llama.cpp/cpu/llama-server.exe"
MODEL = "artifacts/models/gemma-4-E2B-it-Q4_K_M.gguf"


def wait_health(url: str, proc: subprocess.Popen, timeout_s: int = 180) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early: {proc.returncode}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200 and "<html" not in r.read().decode("utf-8", "replace").lower():
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(1)
    raise TimeoutError("server not healthy")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1_000_001)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--port", type=int, default=18092)
    ap.add_argument("--out", default="runs/tier-s-B-tools-off/results.json")
    a = ap.parse_args()

    from omega_g.bench_tier_s import SYSTEM, run
    from omega_g.envcheck import report as machine_report

    out = EXP / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{a.port}"
    pargs = [str(SERVER), "-m", MODEL, "--host", "127.0.0.1", "--port", str(a.port),
             "-t", "4", "-c", "4096", "-ctk", "q8_0", "-ctv", "q8_0", "-ngl", "0", "--reasoning", "off"]
    log = (out.parent / "server.log").open("w", encoding="utf-8", errors="replace")
    err = (out.parent / "server.err.log").open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(pargs, cwd=str(ROOT), stdout=log, stderr=err)
    try:
        wait_health(url, proc)
        rep = run(url, a.n, a.seed, a.n_predict)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log.close()
        err.close()

    vr = subprocess.run([str(SERVER), "--version"], capture_output=True, text=True)
    cmd = ("python EXPERIMENTS/EXP-017-e2b-baseline/run_tier_s.py "
           f"--n {a.n} --seed {a.seed} --n-predict {a.n_predict} --port {a.port} --out {a.out}")
    res = {
        "experiment": "EXP-017 / O1-4 Tier S baseline B (tools=off)",
        "date": "2026-12-03",
        "machine": machine_report(),
        "model": json.loads((EXP / "manifest.json").read_text(encoding="utf-8")),
        "llama_server_version": (vr.stdout + vr.stderr).strip(),
        "command": cmd,
        "condition": rep["condition"],
        "command_in_harness": f"python -m omega_g tier-s --url {url} --n {a.n} --seed {a.seed} --n-predict {a.n_predict}",
        "families": rep["families"],
        "notes": [
            "Stock E2B-it, no OMEGA training, no tools, no verification loop, k=1.",
            "n_predict=256 so answers are not truncated (the earlier 48-token pilot was invalid).",
            "--reasoning off is mandatory: otherwise message.content comes back empty.",
            "tasks_sha256 fixes the exact generated questions; seeds >= 1_000_000 are reserved for sealed builds.",
            "tools=on condition is pending the O8 runtime; do not claim it here.",
        ],
    }
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {f: {"k": r["correct"], "n": r["n"], "ci95": [r["interval"]["ci_low"], r["interval"]["ci_high"]]}
               for f, r in rep["families"].items()}
    print(json.dumps({"results": str(out.relative_to(ROOT)), "summary": summary}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
