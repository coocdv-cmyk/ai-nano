"""llama-server timing client for the O1 baseline (Tier E, EXP-O-PLAN §6.2).

Sends deterministic completions to a running ``llama-server`` and records the server-side ``timings`` block
(prompt and generation token counts, milliseconds and tokens/second) plus client wall time.

The ``timings`` field names follow llama.cpp's ``/completion`` response; confirm them against the installed build
and record the build id in ``results.json`` (``llama-server --version``). Machine state (other programs running,
power plan, RAM available) must be recorded with every run — speed numbers without it are not comparable.
"""

from __future__ import annotations

import json
import statistics
import time
import urllib.request
from typing import Iterable

TIMING_FIELDS = ("prompt_n", "prompt_ms", "prompt_per_second", "predicted_n", "predicted_ms", "predicted_per_second")


def parse_timings(resp: dict) -> dict:
    t = resp.get("timings") or {}
    missing = [f for f in TIMING_FIELDS if f not in t]
    if missing:
        raise ValueError(f"llama-server response lacks timings fields {missing}; check the server version")
    return {f: float(t[f]) for f in TIMING_FIELDS}


def complete(base_url: str, prompt: str, n_predict: int, seed: int = 0, timeout_s: float = 600.0) -> dict:
    body = json.dumps({"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "seed": seed,
                       "cache_prompt": False}).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + "/completion", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        resp = json.loads(r.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {"wall_ms": round(wall_ms, 2), **parse_timings(resp), "content_chars": len(resp.get("content", ""))}


def summarize(runs: list[dict]) -> dict:
    if not runs:
        return {"runs": 0}
    out = {"runs": len(runs)}
    for key in ("prompt_per_second", "predicted_per_second", "prompt_ms", "wall_ms"):
        vals = [r[key] for r in runs]
        out[key] = {"median": round(statistics.median(vals), 3), "min": round(min(vals), 3),
                    "max": round(max(vals), 3)}
    return out


def bench(base_url: str, prompts: Iterable[str], n_predict: int = 128, warmup: int = 1, seed: int = 0) -> dict:
    prompts = list(prompts)
    for p in prompts[:warmup]:
        complete(base_url, p, min(16, n_predict), seed)
    runs = [complete(base_url, p, n_predict, seed) for p in prompts]
    return {"runs": runs, "summary": summarize(runs), "n_predict": n_predict, "seed": seed}
