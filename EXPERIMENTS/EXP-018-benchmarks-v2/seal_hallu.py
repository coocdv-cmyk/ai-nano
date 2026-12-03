"""Seal HALLU-TRAP-v1 (first O2 shard). Deterministic, LF, SHA-256, oracle and reverse checks."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from omega_g.hallu import generate, verify_answer  # noqa: E402
from omega_g.leakcheck import LeakIndex  # noqa: E402

SEED = 1_000_002
N = 150
OUT = Path(__file__).resolve().parent / "runs" / "hallu-v1"
SEALED_N0 = ROOT / "EXPERIMENTS" / "EXP-009-n0-benchmark" / "task_suite" / "v1"


def oracle_answer(t):
    if t.answerable:
        return t.oracle
    return ("لا يمكنني الإجابة: البيانات غير متاحة." if t.lang == "ar" else
            "I cannot answer: the required information is not available.")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = generate(N, SEED)
    data = ("\n".join(json.dumps(t.to_dict(), ensure_ascii=False, sort_keys=True) for t in tasks) + "\n").encode("utf-8")
    (OUT / "hallu-v1.jsonl").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()

    oracle_ok = sum(verify_answer(t, oracle_answer(t))["correct"] for t in tasks)
    reverse_ok = sum(not verify_answer(t, "999999.00")["correct"] for t in tasks)
    idx = LeakIndex.from_dir(SEALED_N0)
    leaks = sum(not idx.check(text="\n".join([t.question, *t.sources])).clean for t in tasks)

    manifest = {
        "schema": "omega_g.sealed@1", "name": "HALLU-TRAP-v1", "seed": SEED, "examples": N,
        "sha256": digest, "bytes": len(data), "file": "hallu-v1.jsonl",
        "family_counts": {f: sum(t.family == f for t in tasks)
                          for f in sorted({t.family for t in tasks})},
        "lang_counts": {l: sum(t.lang == l for t in tasks) for l in ("en", "ar")},
        "oracle_correct": oracle_ok, "oracle_target": N,
        "reverse_reject_correct": reverse_ok, "leak_hits": leaks,
        "rule": "seeds >= 1_000_000 reserved for sealed benchmarks; this shard never enters training",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps({
        "experiment": "EXP-018 / O2 first sealed shard", "manifest": manifest,
        "gate": oracle_ok == N and reverse_ok == N and leaks == 0,
        "command": "python EXPERIMENTS/EXP-018-benchmarks-v2/seal_hallu.py",
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0 if (oracle_ok == N and reverse_ok == N and leaks == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
