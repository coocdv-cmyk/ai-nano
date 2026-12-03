# LFM3-OMEGA-G — Execution Plan (complete, ordered, gated)

> الهدف: موديل صغير جدًا، سريع، متحقق منه، وقوي جدًا في مهامنا. **مفيش ادعاء "أقوى موديل في العالم" بلا جدول §6.3.**
> الأساس: `LiquidAI/LFM3-1.7B` + `llamaindex/OCRia-nano-1` + `omega_g` + `omega_nano`. Gemma 4 E2B محذوف.
> كل مرحلة = hypothesis + baseline + command + `results.json` + machine + tool condition + CI + kill + stop.

## Phase 0 — Truth & hygiene (الآن)
1. `git status` نظيف؛ `research/exp-o` هو الفرع.
2. `python -m pytest -q`.
3. `python -m omega_g doctor` → ready.
4. **license review**: LFM1.0 (<USD10M commercial; NOT Apache-2.0); OCRia modified OpenRAIL-M (<$2M/$2M + no competing parser); LiteParse Apache-2.0; ONNX MIT; no weights committed.
5. no `constructive/`, no historical results, no `task_suite/v1` modifications.

**Gate:** active suite green + no blockers + no unlicensed source in training.
**Kill:** any protected file modified → restore, no training.

## Phase 1 — Baseline B on LFM3 (O1)
- same harness, Q4_K_M, llama.cpp, `--reasoning off`, KV q8_0, t4, ctx4096.
- Tier E speed + Tier S `n=150/family`, `seed=1000001`, tools=off first, tools=on after O8.
- N0-v1 + N0-v2 + Arabic baselines.
- `python EXPERIMENTS/EXP-026-model-compare/run_compare.py --only LFM3-1.7B-Q4_K_M --n 150 ...`
- pilot n=50 already recorded; **n=150 same harness IN PROGRESS**.

**Gate:** `B` recorded with Wilson CI. **Kill:** if can't run in RAM → smaller quant/ctx, record.

## Phase 2 — Benchmarks v2 sealed (O2)
Suites (seeds ≥1,000,000; `-text`+LF; `manifest.json` SHA-256; oracle 100%; reverse check; zero leak):
- N0-v1 preserved; N0-v2-code; N0-v2-reason; OMEGA-LEDGER-v1/v2; OMEGA-PHYS-v1/v2; HALLU-TRAP-v1; SEC-CODE-v1; N0-v2-retrieval; AGENT-TRAJ-v1; AR-CODE-v1; RESEARCH-QA; OMEGA-AUDIT-v1.
- LEDGER expands FIFO/LIFO/weighted average, accruals/prepayments, payroll, multi-period closing, transposition detection, ratio analysis, cash-flow.
- PHYS expands projectile, energy conservation, circuits, `Q=mcΔT`, `pV=nRT`, `v=fλ`, momentum, multi-step; every formula passes `units.check_formula`.
- HALLU-TRAP-v1 already sealed 150. `SEC-CODE-v1` needs building. `RESEARCH-QA` mini built; full 150/jurisdiction pending.

**Gate:** oracle 100%, reverse correct, integrity clean, zero leak. **Kill:** sealed used in training → invalid.

## Phase 3 — Data factory + clean data (O3)
`omega_g.forge`, `schema`, `leakcheck`, `mutation`, `npv`, `units`, `ledger`, `hallu`, `documents`, `research_qa_bench`.

**Mix:** 50% clean public + 50% OMEGA synthetic/verified. **30% Arabic/Egyptian.**
**O3 distribution:** Agentic/Diffs 30%, Debug 15%, Math/Logic 20%, Ledger 15%, Abstention 10%, other 10%.
**Public (license verify BEFORE download):** OpenThoughts-114k trimmed think≤1200 tokens, ToolACE, When2Call, Arabic Wikipedia CC BY-SA, ArabicMMLU (no eval leak), LFM cookbooks reference. **No standards text training. No PII. No client data. No infra_error.**
**Arabic data:** generated LEDGER/PHYS AR + Arabic questions, natural prose CC, **not** sealed tests; code/tool calls stay English.
**Document data via OCRia:** blocks + bbox + source + page; injection text = data; privacy gate; no client data leaves machine.

**Started now:** `omega_g forge --n 2000 ...` → 2000 accepted, leak 0, accepted_without_execution=0.
**Scale target:** ≥20,000 verified examples before O4. **Clean public downloads need license check + explicit approval.**

**Gate:** `TrainingExample.validate()`, `leak_check clean`, `accepted_without_execution=0`, zero sealed leak, `source_license` allowlist, manifest SHA-256.
**Kill:** family acceptance <10% → defer; leak hit → reject shard.

## Phase 4 — Kaggle setup (zero cost first)
- T4×1 then T4×2; fp16 + 4-bit QLoRA. `transformers+peft+trl`, **not Unsloth for LFM3 until support verified**.
- Secrets exactly: `HF_TOKEN`, `HF_DATA_REPO`, `HF_MODEL_ID`, `HF_GRPO_MODEL_ID`. No secrets in repo.
- **Auto-checkpoint every 50 steps** to private HF repo + `resume_from_checkpoint=True`.
- `RESEARCH/KAGGLE-RUNBOOK-LFM3.md`.
- O3 `EXP-019`; active LFM3 skeletons `EXP-027/notebooks/sft.ipynb` + `grpo.ipynb`. Historical `EXP-020/021` Gemma notebooks are superseded, not run.
- Optional cheap paid fallback ONLY after proof on free: spot GPU. See budget.

**Gate:** HF repo checkpoint appears. **Kill:** no checkpoint → don't proceed.

## Phase 5 — O4 SFT (OMEGA-G starts)
- `model_name=LiquidAI/LFM3-1.7B`, LFM3 chat template.
- QLoRA r=64/alpha=128/dropout=.05 on all linear + lm_head + embeddings; 4-bit; grad checkpointing; paged 8-bit AdamW.
- **Assistant-Only Loss Masking** (system/user/tool masked).
- replay 20% old data; dev-only tuning; `EXP-020`.
- dual-mode: no-thinking tool calls; compressed thinking 256-512; never empty content.

**Gate:** dev improves; **forgetting ≤2**. **Kill:** forgetting >4 → lower lr + more replay + one retry.

## Phase 6 — Merge specialists BEFORE GRPO
- four adapters: `code`, `ledger`, `arabic`, `security/tools`.
- TIES/DARE `omega_g.merge.py` **before O5**. Candidate then evaluated. **Kill:** doesn't beat singles on sealed → don't merge.

## Phase 7 — O5 GRPO
`R = r_exec + r_npv + r_abstain + r_format − r_length + r_security`. Frozen `RewardConfig`.
- curriculum easy→hard (success 20–80%).
- verifier rewards only; no reward on unverified.
- **SecurityVerifier** Bandit + Semgrep + Ruff; sealed SEC-CODE-v1.
- NPV normalized `1,500==1500.00`, exclude list markers/dates.
- **random-reward control** same budget. **kill reward hacking.** manual review 50 high-reward before accept. negative published if it wins.
- auto-checkpoint + resume.

**Gate:** H1/H4 moving + beat random control. **Kill:** if can't beat control → negative result; if H1<2× after O5 → stop.

## Phase 8 — DPO + Wake-Sleep
- DPO on verified pairs (chosen/rejected known).
- Wake-Sleep rounds 2–3; replay 20–30%; forgetting guard each round. **Stop:** gain <1 point twice.

## Phase 9 — Compression + speed + runtime (O7/O8)
- merge LoRA → F16 → Q8_0 reference → `llama-imatrix` → TVQ per tensor.
- GGUF ≤3GB; RSS ≤5.5GB at 8K; loss ≤2 vs Q8_0.
- speed ablations: threads, KV q8_0, prompt cache, grammar, n-gram speculation **kill at ≤1.0×**.
- runtime `llama-server` + typed tools + NPV + verify loop + N3 + grammar + **best-of-N k≤3 verifier-selected; k recorded**.
- release matrix extended; every number ← `results.json` + command + machine + condition + CI.

## Phase 10 — OMEGA-AUDIT (A track)
- A1 tool contracts for audit engines (owner engine list at A1/A2).
- A2 synthetic TB EN/AR + sealed OMEGA-AUDIT-v1.
- A3 SearXNG local + offline UAE pack + verify UAE `to_verify` + entailment can only reject.
- A4 EN/AR report templates + grounding + NPV + `omega_g.report`.
- A5 audit trajectories + DPO pairs.
- A7 hash-chained decision log + approve/reject.
- A8 KSA then Egypt.
- OCRia before everything; privacy + no client data leaves; no source-only professional facts.
- **Arabic tests:** full audit report EN+AR, poem, units, etc. **Grounding:** every number `[T#]`, every fact `[n]`, NPV clean. Poem tests are style tests, not factual evidence.

## Phase 11 — Final evaluation (EXP-O-PLAN §6.3 / H1-H8)
Table includes stock LFM3 tools off/on, OMEGA-G tools/verify/k, larger reference 25B/31B tools off/on. Same machine/quant/prompt, CIs, publish losses. **No claim without complete table.**

**H1** LEDGER errors ≤B/5 +≥90%; **H2** +5; **H3**×2; **H4** fabrication≤B/5; **H5** AR gap≤5; **H6** forgetting≤2; **H7** time≤0.7×; **H8** size≤3GB RSS≤5.5GB.

---

# Budget
**$0 first:** laptop + Kaggle ~30h/wk + Colab + HF private. 80–160 GPU hours ≈3–6 wk. **Only after measured proof** spend ~$10–30 spot/Colab; buys speed/capacity not magic. Order: O3 → full FT/adapter depth → extra GRPO seeds.

---

# Status log (what was executed locally)
- LFM3 downloaded; Gemma artifacts removed; OCRia pulled.
- `omega_g.documents`, `ocr` extra, licenses, runbooks, active plan.
- forge 2000 verified synthetic: 2000 accepted, leak0, accepted_without_execution=0, sha256 `ffd3254c…a8bd451a`.
- forge 20000 verified synthetic (o3-v1-20k): 20000 accepted, leak0, accepted_without_execution=0, sha256 `0b5aff77…92ecda`. **Synthetic only; not yet 50/50 public clean.**
- LFM3 n=50 pilot recorded; **n=150 same-harness re-run started**.
- `python -m pytest -q` → **309 passed, 1 skipped** before this step.
- **No OMEGA-G checkpoint yet. No Kaggle training run yet. No claim of superiority.**
