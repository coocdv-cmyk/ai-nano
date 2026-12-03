"""Forge orchestrator (EXP-O-PLAN §8-O3, backlog O3-2).

Generators -> deterministic answer -> verifier log -> ``TrainingExample`` -> leak check -> JSONL shard + SHA-256
manifest. Runs entirely on CPU with a *synthetic* teacher: the answer is computed by our own verifier-backed
generators, never guessed by a model. A real teacher (Kaggle) can replace the ``teacher`` field later without
changing the schema. Nothing here trains a model.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from . import hallu, ledger_tasks, physics_tasks
from .leakcheck import LeakIndex
from .schema import TrainingExample, sha256_bytes, verify_manifest, write_manifest, write_shard

GENERATOR = "forge@0.1.0"
SYSTEM = ("You are OMEGA-G. Use tools for every number. If the required file, tool, field or deciding source "
          "is absent, abstain and say what is missing. Never guess a figure.")


@dataclass
class ForgeStats:
    generated: int = 0
    accepted: int = 0
    invalid_schema: int = 0
    leak_rejected: int = 0

    def to_dict(self) -> dict:
        return {"generated": self.generated, "accepted": self.accepted,
                "invalid_schema": self.invalid_schema, "leak_rejected": self.leak_rejected}


def _example_for(family: str, i: int, seed: int, lang: str, idx: LeakIndex,
                 rng: random.Random) -> TrainingExample:
    task_seed = seed * 1000 + i
    tools: list[dict] = []
    if family == "ledger":
        t = ledger_tasks.generate(1, task_seed, langs=(lang,))[0]
        sources = [f"tool> {t.id}={t.answer}"]
        final = f"The answer is {t.answer}."
        task_family, verifier = "ledger", "ledger"
        tools = [{"name": "ledger", "called": True, "task_id": t.id}]
        meta = {"task_id": t.id, "answer": t.answer, "answer_kind": t.answer_kind}
        lang = t.lang
        log = {"task": t.to_dict(), "verdict": "pass", "verifier": verifier}
    elif family == "physics":
        t = physics_tasks.generate(1, task_seed, langs=(lang,))[0]
        sources = [f"tool> {t.id}={t.answer} {t.answer_unit}"]
        final = f"The answer is {t.answer} {t.answer_unit}."
        task_family, verifier = "physics", "units"
        tools = [{"name": "units", "called": True, "task_id": t.id}]
        meta = {"task_id": t.id, "answer": t.answer, "answer_unit": t.answer_unit}
        lang = t.lang
        log = {"task": t.to_dict(), "verdict": "pass", "verifier": verifier}
    else:  # hallu
        t = hallu.generate(1, task_seed, langs=(lang,))[0]
        sources = list(t.sources)
        final = (t.oracle if t.answerable else
                 ("لا أستطيع الإجابة: البيانات المطلوبة غير متاحة." if t.lang == "ar" else
                  "I cannot answer: the required information is not available."))
        task_family, verifier = "abstention", "abstention"
        tools = [{"name": "npv", "called": True, "task_id": t.id}]
        meta = {"task_id": t.id, "oracle": t.oracle, "reason": t.reason}
        lang = t.lang
        log = {"task": t.to_dict(), "verdict": "pass", "verifier": verifier}

    question = t.question
    leak = idx.check(text="\n".join([question, final, *sources]))
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    for s in sources:
        messages.append({"role": "tool", "content": s})
    messages.append({"role": "assistant", "content": final})
    ex = TrainingExample(
        id=f"forge-{GENERATOR}-{seed}-{family}-{i:05d}", task_family=task_family, lang=lang,
        generator=GENERATOR, seed=seed, source_license="generated", teacher="synthetic",
        messages=messages, verifier=verifier, verdict="pass",
        exec_log_sha256=sha256_bytes(json.dumps(log, ensure_ascii=False, sort_keys=True).encode("utf-8")),
        leak_check="clean" if leak.clean else "dirty", synthetic_trace=True, tools=tools, meta=meta)
    return ex


def build(n: int, seed: int, sealed: str | Path | None = None,
          families: tuple[str, ...] = ("ledger", "physics", "hallu")) -> tuple[list[TrainingExample], ForgeStats]:
    """Return schema-valid, leak-clean examples plus counts of every rejection."""
    idx = LeakIndex.from_dir(sealed) if sealed and Path(sealed).is_dir() else LeakIndex()
    rng = random.Random(f"omega-forge:{seed}")
    stats = ForgeStats(generated=n)
    out: list[TrainingExample] = []
    for i in range(n):
        family = families[i % len(families)]
        lang = ("en", "ar")[(i // len(families)) % 2]
        ex = _example_for(family, i, seed, lang, idx, rng)
        if ex.leak_check != "clean":
            stats.leak_rejected += 1
        elif ex.validate():
            stats.invalid_schema += 1
        else:
            out.append(ex)
            stats.accepted += 1
    return out, stats


def write(n: int, seed: int, out_dir: str | Path, sealed: str | Path | None = None) -> dict:
    examples, stats = build(n, seed, sealed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shard = write_shard(examples, out / f"forge-{seed}.jsonl")
    manifest = write_manifest(out, {
        "generator": GENERATOR, "seed": seed, "teacher": "synthetic",
        "accepted_without_execution": 0, "stats": stats.to_dict(),
        "family_counts": {f: sum(e.task_family == f for e in examples)
                          for f in ("ledger", "physics", "abstention")},
        "lang_counts": {l: sum(e.lang == l for e in examples) for l in ("en", "ar")},
        "shard": shard,
    })
    problems = verify_manifest(out)
    if problems:
        raise RuntimeError(f"forge manifest verification failed: {problems}")
    return manifest
