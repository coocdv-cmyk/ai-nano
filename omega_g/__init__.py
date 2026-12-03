"""OMEGA-G: the EXP-O forge that turns OMEGA-NANO's verifiers into training signal for Gemma 4 E2B.

Every module here is CPU-only, deterministic and testable without a GPU or a model download:

- ``stats``        exact confidence intervals, McNemar, sample sizes (benchmark honesty)
- ``numbers``      bilingual (EN/AR) number extraction and normalisation
- ``npv``          Number Provenance Verifier: every number in an answer must have a source
- ``units``        dimensional analysis, unit conversion and formula checking (physics verifier)
- ``physics_tasks`` sealed-seed physics problem generator with unit-checked answers
- ``hallu``      HALLU-TRAP generator: answerable controls and unanswerable traps (abstention + NPV)
- ``ledger``       double-entry accounting engine with invariants (OMEGA-LEDGER)
- ``ledger_tasks`` sealed-seed accounting/audit problem generator (EN/AR)
- ``rewards``      pre-registered GRPO reward functions (exec, NPV, abstention, format, length)
- ``leakcheck``    n-gram and normalised-AST leak detection against sealed suites
- ``schema``       verified training-example schema, JSONL shards and SHA-256 manifests
- ``mutation``     Mutation Forge: AST bug injection that yields repair tasks with a known fix
- ``merge``        weight merging (linear, task arithmetic, TIES, DARE) on state dicts
- ``forge``        orchestrator: generators -> verifier logs -> schema -> leak check -> shards + manifest
- ``envcheck``     machine readiness report (verifier interpreter, llama.cpp, RAM, disk)
- ``bench_llamacpp`` llama-server timing client for the O1 baseline
- ``bench_tier_s`` Tier S quality harness: stock model vs OMEGA verifiers (tools=off, verify=off, k=1)
- ``report``     skeleton reports: outline -> per-claim grounding gate -> assembly
- ``research_qa_bench`` A2-2 triangulation verdict mini benchmark (confirmed/conflict/insufficient)
- ``runtime``       fast tool layer: GBNF JSON tool calls -> LEDGER/PHYS/NPV engines, optional correction
- ``documents``    OCRia-nano-1 + LiteParse document ingestion (optional `ocr` extra); blocks + bounding boxes

See ``RESEARCH/EXP-O-PLAN.md`` for the programme and ``RESEARCH/EXP-O-BACKLOG.md`` for task status.
"""

__version__ = "0.1.0"
