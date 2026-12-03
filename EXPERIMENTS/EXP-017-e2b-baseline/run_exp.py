"""EXP-017 O1 Tier E baseline runner.

Starts a local llama-server with the downloaded Gemma 4 E2B Q4_K_M GGUF, runs the deterministic
``omega_g.bench_llamacpp`` client, records machine state and peak RSS, and writes ``results.json``.
Every number in that file is therefore tied to this command, the model SHA-256 and the tool condition.
No training, no OMEGA-G checkpoint, no tools: ``tools=off, verify=off, k=1``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EXP = Path(__file__).resolve().parent
MODEL = "artifacts/models/gemma-4-E2B-it-Q4_K_M.gguf"
MANIFEST = EXP / "manifest.json"
SERVERS = {
    "cpu": ROOT / "artifacts/llama.cpp/cpu/llama-server.exe",
    "vulkan": ROOT / "artifacts/llama.cpp/vulkan/llama-server.exe",
}


def wait_health(url: str, proc: subprocess.Popen, timeout_s: int = 180) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                body = r.read().decode("utf-8", "replace")
                if r.status == 200 and "<html" not in body.lower():
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(1)
    raise TimeoutError("llama-server did not become healthy")


def start_rss_sampler(proc: subprocess.Popen) -> tuple[threading.Event, threading.Thread, dict]:
    """Sample the server's working set while the benchmark runs; stop with the returned event."""
    import psutil

    stop = threading.Event()
    holder = {"peak_bytes": 0}

    def loop() -> None:
        p = psutil.Process(proc.pid)
        while not stop.is_set():
            try:
                holder["peak_bytes"] = max(holder["peak_bytes"], p.memory_info().rss)
            except psutil.Error:
                break
            stop.wait(0.25)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return stop, t, holder


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--kv", default="q8_0", choices=["f16", "q8_0"])
    ap.add_argument("--backend", default="cpu", choices=sorted(SERVERS))
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--n-predict", type=int, default=128)
    args = ap.parse_args()

    from omega_g.bench_llamacpp import bench
    from omega_g.envcheck import report as machine_report

    url = f"http://127.0.0.1:{args.port}"
    name = f"e2b-q4km-{args.backend}-t{args.threads}-c{args.ctx}-kv{args.kv}"
    run_dir = EXP / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = (run_dir / "server.log").open("w", encoding="utf-8", errors="replace")
    err = (run_dir / "server.err.log").open("w", encoding="utf-8", errors="replace")
    pargs = [str(SERVERS[args.backend]), "-m", MODEL, "--host", "127.0.0.1", "--port", str(args.port),
             "-t", str(args.threads), "-c", str(args.ctx), "-ctk", args.kv, "-ctv", args.kv,
             "-ngl", "0"]
    proc = subprocess.Popen(pargs, cwd=str(ROOT), stdout=log, stderr=err)
    stop_sampler, sampler, rss = start_rss_sampler(proc)
    machine = machine_report()
    cmd = " ".join(["python", str(Path(__file__).relative_to(ROOT)),
                    "--threads", str(args.threads), "--ctx", str(args.ctx), "--kv", args.kv,
                    "--backend", args.backend, "--port", str(args.port),
                    "--n-predict", str(args.n_predict)])
    try:
        wait_health(url, proc)
        b = bench(url, ["def fibonacci(n):", "اشرح قانون نيوتن الثاني باختصار.",
                        "Compute 17% VAT on 2,450.00:"], args.n_predict)
        (run_dir / "bench.json").write_text(json.dumps(b, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        stop_sampler.set()
        sampler.join(timeout=2)
        peak = round(rss["peak_bytes"] / (1024 * 1024), 2)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log.close()
        err.close()

    vr = subprocess.run([str(SERVERS[args.backend]), "--version"], capture_output=True, text=True)
    ver = (vr.stdout + vr.stderr).strip()
    results = {
        "experiment": "EXP-017-O1-Tier-E-baseline",
        "date": "2026-12-03",
        "machine": machine,
        "model": json.loads(MANIFEST.read_text(encoding="utf-8")),
        "llama_server_version": ver,
        "condition": {"tools": "off", "verify_loop": "off", "k": 1, "quant": "Q4_K_M",
                      "backend": args.backend, "threads": args.threads, "ctx": args.ctx,
                      "cache_type_k": args.kv, "cache_type_v": args.kv, "n_gpu_layers": 0,
                      "seed": 0, "n_predict": args.n_predict, "prompts": 3},
        "command": cmd,
        "summary": b["summary"],
        "peak_rss_mb": peak,
        "raw": str((run_dir / "bench.json").relative_to(ROOT).as_posix()),
        "notes": [
            "Stock Gemma 4 E2B-it, no OMEGA training, no tools, no verification loop.",
            "tok/s is server-side decode speed; it is NOT task-completion speed (EXP-O-PLAN §5-I8).",
            "RAM available before the run is recorded in machine.ram_available_gb; mmap was enabled by llama.cpp default.",
            "Three prompts only: medians are descriptive, not an accuracy confidence interval.",
        ],
    }
    out = run_dir / "results.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"results": str(out.relative_to(ROOT)), "summary": b["summary"], "peak_rss_mb": peak},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
