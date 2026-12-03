# EXP-027 — LFM3-OMEGA-G (LFM3-1.7B + OCRia-nano-1)

**Status:** active base-model change, **not a measured improvement yet.** No OMEGA-G checkpoint.
Base: `LiquidAI/LFM3-1.7B` Q4_K_M `artifacts/models/LFM3-1.7B-Q4_K_M.gguf` (sha256 `3793e1e6…93c4`, LFM1.0).
OCR front-end: `llamaindex/OCRia-nano-1` via LiteParse (8.1M, not weight-merged, license review before production).
Gemma 4 E2B artifacts were removed; historical EXP-017/EXP-026 results are preserved.

## What was executed locally
```
python -m omega_g forge --n 2000 --seed 42 --out artifacts/forge/lfm3-omega-g/o3-v1 \
  --sealed EXPERIMENTS/EXP-009-n0-benchmark/task_suite/v1
pip install liteparse && python -c "from liteparse import models; models.pull('ocria-nano')"
```
`forge-o3-v1-manifest.json`: 2000/2000 accepted, `accepted_without_execution=0`, `leak_rejected=0`, 667 ledger/667 physics/666 abstention, 1001 en/999 ar, sha256 `ffd3254c…a8bd451a`.
Tests: `python -m pytest -q` after `omega_g.documents` addition.

## Next
Same OMEGA training pipeline on LFM3: O3-v1 (+50/50 clean public +30% Arabic) → O4 SFT assistant-only masking → TIES/DARE before O5 GRPO (+curriculum +security +random control) → DPO → Wake-Sleep → TVQ → O8 runtime. `RESEARCH/LFM3-OMEGA-G-PLAN.md`, `RESEARCH/LFM3-DATA-SOURCES.md`, `RESEARCH/KAGGLE-RUNBOOK-LFM3.md`.
