"""O1-4 tools=on measurement: LLM -> GBNF tool call -> OMEGA engine (+optional NPV correction)."""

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


def wait_health(url, proc, timeout_s=180):
    end = time.monotonic() + timeout_s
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


def taxonomy(rows):
    counts = {}
    for r in rows:
        if r["correct"]:
            key = "correct"
        elif not r["tool_call_ok"] or not r["tool_ok"]:
            key = "tool_call_error"
        elif not r["npv"]["ok"]:
            key = "npv_violation"
        elif r["family"] == "physics":
            key = "unit_conversion"
        elif r["lang"] == "ar":
            key = "arabic"
        else:
            key = "other"
        counts[key] = counts.get(key, 0) + 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1_000_001)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--port", type=int, default=18094)
    ap.add_argument("--out-dir", default="runs/tools-on")
    a = ap.parse_args()

    from omega_g import ledger_tasks, physics_tasks
    from omega_g.envcheck import report as machine_report
    from omega_g.runtime import ToolRegistry, run_task
    from omega_g.stats import summarize

    out_dir = EXP / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{a.port}"
    pargs = [str(SERVER), "-m", MODEL, "--host", "127.0.0.1", "--port", str(a.port),
             "-t", "4", "-c", "4096", "-ctk", "q8_0", "-ctv", "q8_0", "-ngl", "0", "--reasoning", "off"]
    log = (out_dir / "server.log").open("w", encoding="utf-8", errors="replace")
    err = (out_dir / "server.err.log").open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(pargs, cwd=str(ROOT), stdout=log, stderr=err)
    try:
        wait_health(url, proc)
        led = ledger_tasks.generate(a.n, a.seed)
        phy = physics_tasks.generate(a.n, a.seed)
        registry = ToolRegistry.from_tasks(led, phy)
        results = {}
        for verify in (False, True):
            rows = []
            for fam, tasks in (("ledger", led), ("physics", phy)):
                for t in tasks:
                    rows.append(run_task(url, t, fam, registry, verify, a.n_predict))
            per_family = {}
            for fam in ("ledger", "physics"):
                fr = [r for r in rows if r["family"] == fam]
                k = sum(r["correct"] for r in fr)
                per_family[fam] = {"k": k, "n": len(fr), "interval": summarize(k, len(fr)),
                                   "tool_calls_ok": sum(r["tool_call_ok"] for r in fr),
                                   "tool_ok": sum(r["tool_ok"] for r in fr),
                                   "npv_ok": sum(r["npv"]["ok"] for r in fr),
                                   "corrections": sum(r["correction_used"] for r in fr)}
            name = "tools-on-verify-on" if verify else "tools-on-verify-off"
            payload = {"experiment": "EXP-017 / O1-4 " + name, "date": "2026-12-03",
                       "machine": machine_report(),
                       "model": json.loads((EXP / "manifest.json").read_text(encoding="utf-8")),
                       "condition": {"tools": "on", "verify": "on" if verify else "off", "k": 1,
                                     "temperature": 0.0, "reasoning": "off", "grammar": "GBNF JSON tool call",
                                     "n_predict": a.n_predict, "seed": a.seed},
                       "command": ("python EXPERIMENTS/EXP-017-e2b-baseline/run_tools_on.py "
                                   f"--n {a.n} --seed {a.seed} --n-predict {a.n_predict} --port {a.port}"),
                       "families": per_family, "failure_taxonomy": taxonomy(rows), "rows": rows}
            (out_dir / f"{name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
            results[name] = {f: {"k": v["k"], "n": v["n"], "ci95": [v["interval"]["ci_low"],
                                                                       v["interval"]["ci_high"]]}
                             for f, v in per_family.items()}
            results[name]["failure_taxonomy"] = payload["failure_taxonomy"]
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log.close(); err.close()
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
