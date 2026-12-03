"""N0-v1 reasoning-track baseline (tools=off) with stock E2B, via llama-server chat endpoint."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
N0 = ROOT / "EXPERIMENTS" / "EXP-009-n0-benchmark"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(N0))
SERVER = ROOT / "artifacts/llama.cpp/cpu/llama-server.exe"
MODEL = "artifacts/models/gemma-4-E2B-it-Q4_K_M.gguf"


def health(url, proc, timeout=180):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited: {proc.returncode}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200 and "<html" not in r.read().decode("utf-8", "replace").lower():
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(1)
    raise TimeoutError("server not healthy")


def canon_answer(raw: str, canon: str) -> str:
    """Normalise a model answer to the harness's canonical form without touching the frozen harness."""
    from omega_g.numbers import extract_numbers
    if canon == "frac":
        m = re.search(r"\\frac\{(\d+)\}\{(\d+)\}", raw) or re.search(r"(\d+)\s*/\s*(\d+)", raw)
        if m:
            return f"{m.group(1)}/{m.group(2)}"
    vals = [t.value for t in extract_numbers(raw) if t.valid]
    if canon in ("int", "frac") and vals:
        return str(vals[0])
    return " ".join(raw.casefold().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18096)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--out", default="runs/n0-v1-reasoning-tools-off/results.json")
    a = ap.parse_args()

    from harness import answer_digest, load_reasoning_tasks, verify_integrity
    from omega_g.envcheck import report as machine_report
    from omega_g.stats import summarize

    integrity = verify_integrity(strict=True)
    tasks = load_reasoning_tasks()
    url = f"http://127.0.0.1:{a.port}"
    out = EXP / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    pargs = [str(SERVER), "-m", MODEL, "--host", "127.0.0.1", "--port", str(a.port),
             "-t", "4", "-c", "4096", "-ngl", "0", "--reasoning", "off"]
    log = (out.parent / "server.log").open("w", encoding="utf-8", errors="replace")
    err = (out.parent / "server.err.log").open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(pargs, cwd=str(ROOT), stdout=log, stderr=err)
    rows = []
    try:
        health(url, proc)
        for t in tasks:
            body = json.dumps({"messages": [
                {"role": "system", "content": "Reply with ONLY the final answer. No explanation."},
                {"role": "user", "content": t.statement}],
                "temperature": 0.0, "max_tokens": a.n_predict, "stream": False}).encode("utf-8")
            req = urllib.request.Request(url + "/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=600) as r:
                raw = json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]
            canonical = canon_answer(raw, t.canon)
            rows.append({"id": t.id, "canon": t.canon, "raw": raw, "canonical": canonical,
                         "correct": answer_digest(canonical, t.canon) == t.answer_sha256})
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log.close(); err.close()
    k = sum(r["correct"] for r in rows)
    res = {"experiment": "EXP-017 / O1-4 N0-v1 reasoning baseline (tools=off)", "date": "2026-12-03",
           "machine": machine_report(), "model": json.loads((EXP / "manifest.json").read_text(encoding="utf-8")),
           "integrity": integrity, "condition": {"tools": "off", "verify": "off", "k": 1,
                                                   "temperature": 0.0, "n_predict": a.n_predict},
           "command": "python EXPERIMENTS/EXP-017-e2b-baseline/run_n0_reasoning.py",
           "k": k, "n": len(rows), "interval": summarize(k, len(rows)), "rows": rows,
           "scope": "reasoning track only; code and retrieval tracks need the O8 runtime"}
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"k": k, "n": len(rows), "ci95": [res["interval"]["ci_low"], res["interval"]["ci_high"]],
                      "results": str(out.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
