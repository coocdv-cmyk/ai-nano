"""Head-to-head: Gemma 4 E2B-it vs LFM3-1.7B on the same machine and harness.

Measures (1) server speed, (2) O1-4 Tier S tools=off on the same 150+150 tasks, (3) Arabic/English
generation (audit report + poem) with token counts, chars, words and seconds. No claim is made about
superiority without these numbers; Google's and Liquid's published benchmarks are quoted separately.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EXP = Path(__file__).resolve().parent
SERVER = ROOT / "artifacts/llama.cpp/cpu/llama-server.exe"

MODELS = [
    {"name": "gemma-4-E2B-it-Q4_K_M", "path": "artifacts/models/gemma-4-E2B-it-Q4_K_M.gguf",
     "manifest": "EXPERIMENTS/EXP-017-e2b-baseline/manifest.json"},
    {"name": "LFM3-1.7B-Q4_K_M", "path": "artifacts/models/LFM3-1.7B-Q4_K_M.gguf",
     "manifest": "EXPERIMENTS/EXP-026-model-compare/manifest_lfm.json"},
]

PROMPTS = {
    "ar_report": "اكتب تقرير مدقق حسابات قصير بثلاثة أقسام: المقدمة، النتائج، والتوصيات. اذكر أرقاماً توضيحية.",
    "ar_poem": "اكتب قصيدة قصيرة بالعربية الفصحى عن الأمانة في المهنة، من خمسة أبيات.",
    "en_report": "Write a short audit report with three sections: Introduction, Findings, Recommendations. Include example figures.",
    "en_poem": "Write a short five-line English poem about honesty in the audit profession.",
}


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


def rss_sampler(proc):
    import psutil
    stop, box = threading.Event(), {"peak": 0}
    def loop():
        p = psutil.Process(proc.pid)
        while not stop.is_set():
            try:
                box["peak"] = max(box["peak"], p.memory_info().rss)
            except psutil.Error:
                break
            stop.wait(0.25)
    threading.Thread(target=loop, daemon=True).start()
    return stop, box


def chat(url, messages, max_tokens=256, temperature=0.0, extra=None):
    payload = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens, "stream": False}
    payload.update(extra or {})
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read().decode("utf-8"))


def generation_tests(url):
    out = {}
    for key, prompt in PROMPTS.items():
        t0 = time.perf_counter()
        d = chat(url, [{"role": "user", "content": prompt}], max_tokens=512,
                 temperature=0.1, extra={"top_k": 50, "repeat_penalty": 1.1})
        text = d["choices"][0]["message"]["content"]
        usage, timings = d.get("usage", {}), d.get("timings", {})
        out[key] = {"prompt": prompt, "content": text, "completion_tokens": usage.get("completion_tokens"),
                    "chars": len(text), "words": len(text.split()), "lines": text.count("\n") + 1,
                    "decode_tok_s": timings.get("predicted_per_second"),
                    "wall_s": round(time.perf_counter() - t0, 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18100)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--only", help="run only the named model, e.g. LFM3-1.7B-Q4_K_M")
    a = ap.parse_args()
    from omega_g.bench_llamacpp import bench
    from omega_g.bench_tier_s import run as tier_run
    from omega_g.envcheck import report as machine_report

    out = EXP / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    models = MODELS if not a.only else [m for m in MODELS if m["name"] == a.only]
    results = {"date": "2026-12-03", "machine": machine_report(), "models": {},
               "condition": {"quant": "Q4_K_M", "threads": 4, "ctx": 4096, "kv": "q8_0",
                             "reasoning": "off", "temperature_quality": 0.0,
                             "temperature_generation": 0.1, "top_k": 50, "repeat_penalty": 1.1,
                             "tools": "off", "verify": "off", "k": 1, "n": a.n,
                             "n_predict": a.n_predict, "seed": 1_000_001}}
    for idx, m in enumerate(models):
        port = a.port + idx
        url = f"http://127.0.0.1:{port}"
        pargs = [str(SERVER), "-m", m["path"], "--host", "127.0.0.1", "--port", str(port),
                 "-t", "4", "-c", "4096", "-ctk", "q8_0", "-ctv", "q8_0", "-ngl", "0", "--reasoning", "off"]
        log = (out.parent / f"{m['name']}-server.log").open("w", encoding="utf-8", errors="replace")
        err = (out.parent / f"{m['name']}-server.err.log").open("w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(pargs, cwd=str(ROOT), stdout=log, stderr=err)
        stop, box = rss_sampler(proc)
        try:
            health(url, proc)
            speed = bench(url, ["def fibonacci(n):", "اشرح قانون نيوتن الثاني باختصار.",
                                "Compute 17% VAT on 2,450.00:"], a.n_predict)
            quality = tier_run(url, a.n, 1_000_001, a.n_predict)
            gen = generation_tests(url)
        finally:
            stop.set()
            time.sleep(0.5)
            peak = round(box["peak"] / (1024 * 1024), 2)
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
            log.close(); err.close()
        results["models"][m["name"]] = {
            "manifest": m["manifest"], "peak_rss_mb": peak,
            "speed": speed["summary"], "quality": quality["families"], "generation": gen,
            "command": ("python EXPERIMENTS/EXP-026-model-compare/run_compare.py "
                        f"--port {a.port} --n {a.n} --n-predict {a.n_predict}"),
        }
        print("DONE", m["name"], flush=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"results": str(out.relative_to(ROOT)),
                      "models": list(results["models"])}, indent=2))


if __name__ == "__main__":
    main()
