"""Tier S baseline harness for O1-4 (EXP-O-PLAN §6.2).

Runs the *stock* model through llama.cpp's OpenAI-compatible chat endpoint and scores its final answer with
OMEGA's own verifiers. No tools, no verification loop, one attempt (``tools=off, verify=off, k=1``).
The prompt deliberately forbids explanation so a single short answer can be parsed without ambiguity.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from decimal import Decimal
from pathlib import Path

from . import hallu, ledger_tasks, physics_tasks
from .numbers import extract_numbers
from .stats import summarize

SYSTEM = "You are a precise calculator. Reply with ONLY the final numeric answer. No explanation, no units unless asked."


def chat(base_url: str, system: str, user: str, n_predict: int = 256,
         temperature: float = 0.0, timeout_s: float = 600.0) -> dict:
    body = json.dumps({"messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}],
                       "temperature": temperature, "max_tokens": n_predict, "stream": False}).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        resp = json.loads(r.read().decode("utf-8"))
    raw = resp["choices"][0]["message"]["content"]
    return {"answer": raw, "wall_ms": round((time.perf_counter() - t0) * 1000, 2),
            "usage": resp.get("usage", {})}


def _value(text: str) -> Decimal | None:
    vals = [t.value for t in extract_numbers(text) if t.valid]
    return vals[-1] if vals else None


def run_ledger(base_url: str, n: int, seed: int, n_predict: int = 256, langs=("en", "ar")) -> dict:
    tasks = ledger_tasks.generate(n, seed, langs=langs)
    tasks_sha = hashlib.sha256(json.dumps([t.to_dict() for t in tasks], ensure_ascii=False,
                                          sort_keys=True).encode("utf-8")).hexdigest()
    rows = []
    for t in tasks:
        r = chat(base_url, SYSTEM, t.question + "\nAnswer:", n_predict)
        rows.append({"id": t.id, "family": "ledger", "lang": t.lang, "question": t.question,
                     "expected": t.answer, "raw": r["answer"], "value": str(_value(r["answer"])),
                     "correct": bool(ledger_tasks.verify_answer(t, r["answer"])), "wall_ms": r["wall_ms"]})
    k = sum(x["correct"] for x in rows)
    return {"family": "ledger", "n": len(rows), "correct": k, "interval": summarize(k, len(rows)),
            "tasks_sha256": tasks_sha, "rows": rows}


def run_physics(base_url: str, n: int, seed: int, n_predict: int = 256, langs=("en", "ar")) -> dict:
    tasks = physics_tasks.generate(n, seed, langs=langs)
    tasks_sha = hashlib.sha256(json.dumps([t.to_dict() for t in tasks], ensure_ascii=False,
                                          sort_keys=True).encode("utf-8")).hexdigest()
    rows = []
    for t in tasks:
        r = chat(base_url, SYSTEM, t.question + f"\nAnswer in {t.answer_unit}:", n_predict)
        v = _value(r["answer"])
        ok = v is not None and physics_tasks.verify_answer(t, float(v), t.answer_unit)
        rows.append({"id": t.id, "family": "physics", "lang": t.lang, "question": t.question,
                     "expected": f"{t.answer} {t.answer_unit}", "raw": r["answer"],
                     "value": str(v), "correct": bool(ok), "wall_ms": r["wall_ms"]})
    k = sum(x["correct"] for x in rows)
    return {"family": "physics", "n": len(rows), "correct": k, "interval": summarize(k, len(rows)),
            "tasks_sha256": tasks_sha, "rows": rows}


def run(base_url: str, n: int, seed: int, n_predict: int = 256, families=("ledger", "physics")) -> dict:
    out = {"condition": {"tools": "off", "verify_loop": "off", "k": 1, "temperature": 0.0,
                         "reasoning": "off (llama-server --reasoning off; Gemma 4 auto-thought otherwise consumes the token budget)",
                         "n_predict": n_predict, "seed": seed, "endpoint": "/v1/chat/completions",
                         "system": SYSTEM},
           "families": {}}
    for fam in families:
        out["families"][fam] = (run_ledger if fam == "ledger" else run_physics)(base_url, n, seed, n_predict)
    return out
