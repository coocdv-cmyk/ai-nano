"""``python -m omega_g <command>`` — EXP-O forge tools.

Commands:
  doctor                       machine readiness report (JSON)
  gen-ledger  --n --seed --out OMEGA-LEDGER tasks as JSONL
  gen-physics --n --seed --out OMEGA-PHYS tasks as JSONL
  gen-hallu   --n --seed --out HALLU-TRAP tasks as JSONL
  npv --answer TEXT --source TEXT [--source TEXT ...]
  stats --k --n                exact interval for k successes out of n
  leakcheck --sealed DIR --file JSONL   leak hits of a JSONL file against a sealed suite
  bench-llamacpp --url URL [--n-predict N] [--prompts FILE]
  forge --n N --seed S --out DIR [--sealed DIR]   verified training shards + SHA-256 manifest
  tier-s --url URL [--n N] [--seed S] [--n-predict N] [--out FILE]   stock-model Tier S baseline
  research-qa --n N [--seed S] [--out FILE]   A2-2 triangulation verdict mini benchmark
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _write_jsonl(rows: list[dict], out: str | None) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(text.encode("utf-8"))
        print(json.dumps({"written": out, "rows": len(rows)}))
    else:
        sys.stdout.write(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m omega_g", description="EXP-O forge tools")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")
    for name in ("gen-ledger", "gen-physics", "gen-hallu"):
        p = sub.add_parser(name)
        p.add_argument("--n", type=int, default=16)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out")
    p = sub.add_parser("npv")
    p.add_argument("--answer", required=True)
    p.add_argument("--source", action="append", default=[])
    p = sub.add_parser("stats")
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    p = sub.add_parser("leakcheck")
    p.add_argument("--sealed", required=True)
    p.add_argument("--file", required=True)
    p = sub.add_parser("bench-llamacpp")
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--n-predict", type=int, default=128)
    p.add_argument("--prompts")
    p = sub.add_parser("forge")
    p.add_argument("--n", type=int, default=18)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--sealed")
    p = sub.add_parser("research-qa")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=1_000_003)
    p.add_argument("--out")
    p = sub.add_parser("tier-s")
    p.add_argument("--url", default="http://127.0.0.1:18080")
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--n-predict", type=int, default=256)
    p.add_argument("--out")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Arabic task text on a cp1252 Windows console

    if args.cmd == "doctor":
        from .envcheck import report
        rep = report()
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if rep["ready_for_O0_gate"] else 1
    if args.cmd == "gen-ledger":
        from .ledger_tasks import generate
        _write_jsonl([t.to_dict() for t in generate(args.n, args.seed)], args.out)
        return 0
    if args.cmd == "gen-physics":
        from .physics_tasks import generate
        _write_jsonl([t.to_dict() for t in generate(args.n, args.seed)], args.out)
        return 0
    if args.cmd == "gen-hallu":
        from .hallu import generate
        _write_jsonl([t.to_dict() for t in generate(args.n, args.seed)], args.out)
        return 0
    if args.cmd == "npv":
        from .npv import NumberProvenanceVerifier
        res = NumberProvenanceVerifier().check(args.answer, args.source)
        print(json.dumps(res.to_dict(), ensure_ascii=False))
        return 0 if res.ok else 1
    if args.cmd == "stats":
        from .stats import summarize
        print(json.dumps(summarize(args.k, args.n)))
        return 0
    if args.cmd == "leakcheck":
        from .leakcheck import LeakIndex
        idx = LeakIndex.from_dir(args.sealed)
        dirty = 0
        for i, line in enumerate(Path(args.file).read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            text = json.dumps(row, ensure_ascii=False)
            rep = idx.check(text=text)
            if not rep.clean:
                dirty += 1
                print(json.dumps({"line": i + 1, "ngram_hits": rep.ngram_hits, "examples": rep.examples}))
        print(json.dumps({"sealed_files": idx.files, "dirty_rows": dirty}))
        return 0 if dirty == 0 else 1
    if args.cmd == "research-qa":
        from .research_qa_bench import generate, verify
        items = generate(args.n, args.seed)
        rows = [verify(i) for i in items]
        payload = {"n": len(rows), "ok": sum(r["ok"] for r in rows),
                   "items": [i.to_dict() for i in items], "checks": rows}
        text = json.dumps(payload, indent=2, ensure_ascii=False)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if all(r["ok"] for r in rows) else 1
    if args.cmd == "tier-s":
        from .bench_tier_s import run
        rep = run(args.url, args.n, args.seed, args.n_predict)
        text = json.dumps(rep, indent=2, ensure_ascii=False)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    if args.cmd == "forge":
        from .forge import write
        print(json.dumps(write(args.n, args.seed, args.out, args.sealed), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "bench-llamacpp":
        from .bench_llamacpp import bench
        prompts = (Path(args.prompts).read_text(encoding="utf-8").split("\n---\n") if args.prompts
                   else ["def fibonacci(n):", "اشرح قانون نيوتن الثاني باختصار.", "Compute 17% VAT on 2,450.00:"])
        print(json.dumps(bench(args.url, prompts, args.n_predict), indent=2, ensure_ascii=False))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
