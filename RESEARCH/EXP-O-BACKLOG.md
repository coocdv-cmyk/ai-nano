# EXP-O Backlog — the shared task board

Rules: claim an item by setting `doing (<machine>)`; close it with `done` and **evidence** (test, `results.json`,
commit). One item per commit where possible. Owner decisions are marked **OWNER**. Plan: `RESEARCH/EXP-O-PLAN.md`.

Machines: **A** = i7-7820HQ laptop, 7.4 GB RAM, Windows, Microsoft Store Python 3.10 (verifier interpreter broken
until a venv exists). **B** = the owner's second development PC — recorded 2026-12-03 with `python -m omega_g doctor`:
Windows 11 (10.0.26200), Intel i5-1135G7 (8 logical CPUs), 15.66 GB total / 3.69 GB available RAM, 454.8 GB free
disk, Python 3.13.15, `verifier_interpreter.ok=true` (pytest 8.4.2), `ready_for_O0_gate=true`, llama.cpp binaries
not yet installed. No venv needed on B (not a Store Python).

Last updated: 2026-12-03 (machine A).

## O0 — Foundation and repairs

| ID | Task | Status | Evidence / notes |
|---|---|---|---|
| O0-1 | Branch `research/exp-o` | done | `origin/research/exp-o`; PR #5 merged the memo into `master` (`4dfff01`) |
| O0-2 | Project venv on each machine; `python -m omega_g doctor` → `ready_for_O0_gate: true` | todo (A, B) | A reports `verifier subprocess cannot run pytest` (P1). Needs a pip download → owner approval on A |
| O0-3 | P1 code fix: distinguish `infra_error` from test failure in `omega_nano/brain/repair.py::run_pytest` and `EXP-009 harness.py` | todo | Workarounds already in `omega_g`: `rewards.compute_reward` drops `infra_error`; `mutation.pytest_runner` raises on `999`. Touches `omega_nano/` → needs a test + reason in the commit |
| O0-4 | P2: N5 test depends on git-ignored `EXP-012 .../mtp-self.pt` | todo | Options: commit with SHA-256 and `-text`, regenerate by command, or explicit skip with reason |
| O0-5 | P3: bare `pytest` runs only the active suite | done | `pyproject.toml` `testpaths`; `python -m pytest --collect-only -q` → 225 tests |
| O0-6 | P11: frozen suites must write to `tmp_path`, not into `constructive/` | todo | frozen code — needs owner approval |
| O0-7 | CI red on `ubuntu-latest / 3.10` since 2026-11-18 (every run) | todo | logs need a signed-in GitHub session; same CI test list passes on machine A (165 passed, 1 skipped) |
| O0-8 | Read and classify `omega_nano/brain/evolver.py` (curriculum candidate) | todo | |
| O0-9 | Project licence (proposal: Apache-2.0 + NOTICE for Gemma) | done | owner approved; `LICENSE` (Apache-2.0 full text) + `NOTICE` (Gemma/llama.cpp attribution) committed |
| O0-10 | Sandbox policy for model-written code (WSL2/Docker available?) | done | `DECISIONS/ADR-0002-model-code-sandbox.md`: WSL2/Docker else Windows Job Object + temp folder, no secrets |
| O0-11 | `PROJECT-STATE.md`, `AGENTS.md`, `CLAUDE.md` refreshed for EXP-O | done | this commit |

## O1 — Baseline measurement (EXP-017)

| ID | Task | Status | Evidence / notes |
|---|---|---|---|
| O1-1 | Install llama.cpp (official release, AVX2 + Vulkan builds) | done (machine B) | `b12939`, SHA-256 manifests in `EXPERIMENTS/EXP-017-e2b-baseline/llama_manifest.json`; binaries in git-ignored `artifacts/llama.cpp/` |
| O1-2 | Download Gemma 4 E2B-it GGUF Q4_K_M (3,106,738,272 B) and Q8_0 (reference, 5,048,352,864 B) | done (machine B) | SHA-256 Q4_K_M `740185b2…4b8` (`manifest.json`), Q8_0 `605d3c26…fdd32d053` (`manifest_q8.json`); both in git-ignored `artifacts/models/`, sources verified Apache-2.0 |
| O1-3 | Tier E on machine A: threads 3/4, KV f16/q8_0, ctx 4K/8K, Vulkan vs CPU | done (machine B) | 5 configs measured with reproducible `run_exp.py`; `EXPERIMENTS/EXP-017-e2b-baseline/results.json`; fastest CPU decode 8.547 tok/s, Vulkan slower at 7.016 tok/s (negative result) |
| O1-4 | Tier S baseline B (LEDGER, PHYS, N0-v1) with `tools=off` and `tools=on` | doing (machine B) | **B tools=off**: LEDGER 21/150 = 14.0% [8.88%,20.60%], PHYS 2/150 = 1.33% [0.16%,4.73%]; **N0-v1 reasoning** 4/12 = 33.3% [9.9%,65.1%] (code/retrieval tracks pending O8 runtime); `--n-predict 256`, `--reasoning off`, seed 1,000,001, 0 empty answers. `tools=on, verify=off|on` measurement IN PROGRESS with GBNF tool layer (`omega_g/runtime.py`) |
| O1-5 | Tier P on Kaggle (EvalPlus, LCB date-filtered, GSM8K, GSM-Symbolic, MATH-500, BFCL, ArabicMMLU, MMLU-Pro subset incl. physics) | todo | pin versions in the EXP-017 README |
| O1-6 | Reference "bigger model" (26B-A4B) on Kaggle under §6.3 protocol | todo | |

## O2 — Benchmarks v2 (EXP-018)

| ID | Task | Status | Evidence / notes |
|---|---|---|---|
| O2-1 | OMEGA-LEDGER generator | done v0.1 | `omega_g/ledger_tasks.py`, 8 families EN/AR; `tests/omega_g/test_og_ledger.py` |
| O2-1b | LEDGER v0.2 families: inventory FIFO/LIFO/weighted average, accruals & prepayments, payroll, multi-period closing, transposition-error detection, ratio analysis, cash-flow statement | todo | each family needs an invariant, not only an answer |
| O2-2 | OMEGA-PHYS generator with unit-checked answers | done v0.1 | `omega_g/physics_tasks.py`, 8 families EN/AR; `tests/omega_g/test_og_units_physics.py` |
| O2-2b | PHYS v0.2: projectile motion, energy conservation, series/parallel circuits, heat `Q=m·c·ΔT`, ideal gas `pV=nRT`, waves `v=fλ`, momentum/collisions, multi-step problems | todo | keep every formula passing `units.check_formula` |
| O2-3 | HALLU-TRAP generator (missing files, fake APIs, under-determined questions) | done v0.1 (machine B) | `omega_g/hallu.py`: 6 families, 1/6 answerable control, EN/AR, deterministic; `verify_answer` = abstention + NPV; `python -m omega_g gen-hallu`; `tests/omega_g/test_og_hallu.py` (6 tests) → `tests/omega_g` 109 passed |
| O2-4 | N0-v2-code via Mutation Forge on libraries excluded from training | todo | engine done: `omega_g/mutation.py` |
| O2-5 | AGENT-TRAJ harness (multi-turn tool episodes, step budget) | todo | reuse `omega_nano` tools + `run_pytest` |
| O2-6 | AR-CODE paired EN/AR coding tasks | todo | |
| O2-7 | Seal v2 suites: `-text` + LF in `.gitattributes`, `manifest.json` SHA-256, oracle 100%, reverse check (bug fails / fix passes) | doing (machine B) | first shard **HALLU-TRAP-v1 sealed**: 150 tasks, seed 1,000,002, SHA-256 `85673682…78`, oracle 150/150, reverse 150/150, 0 leak hits (`EXPERIMENTS/EXP-018-benchmarks-v2/`). LEDGER/PHYS/N0-v2 shards still todo |

## O3 — Forge (EXP-019)

| ID | Task | Status | Evidence / notes |
|---|---|---|---|
| O3-1 | Verifier components: NPV, units, ledger invariants, rewards, leak check, schema, mutation | done v0.1 | `omega_g/*`, 103 tests in `tests/omega_g` (all forge, research and audit modules) (incl. `test_og_adversarial.py`: graders survive hostile model output) |
| O3-2 | Forge orchestrator: generators → teacher samples → verifiers → schema → leak check → shards + manifest | done v0.1 (machine B) | `omega_g/forge.py` + CLI `python -m omega_g forge`: ledger/physics/hallu generators → verifier log SHA-256 → `TrainingExample` → N0-v1 leak check → JSONL + manifest; 3 tests in `tests/omega_g/test_og_forge.py` (99 in `tests/omega_g`). Synthetic teacher only; real Kaggle teacher still todo |
| O3-3 | Kaggle teacher notebook (llama.cpp CUDA, Gemma 4 26B-A4B Q4, k samples/problem) | todo | measure throughput; never assume it |
| O3-4 | Trajectory format: chat template with tool calls + thinking block for Gemma 4 | todo | verify the official Gemma 4 chat/tool template before writing data |
| O3-5 | Clean-code corpus for the Mutation Forge (allow-listed licences, SHA-256 manifest) | todo | |

## O4–O6 — Training (EXP-020…022, Kaggle/Colab)

| ID | Task | Status | Evidence / notes |
|---|---|---|---|
| O4-1 | Unsloth QLoRA SFT notebook for Gemma 4 E2B | notebook ready (not run) | `EXPERIMENTS/EXP-020-sft/notebook.ipynb`: assistant-only loss masking, 50/50 data mix, dual-mode, 20% replay; needs Kaggle/HF account |
| O5-1 | GRPO notebook wired to `omega_g.rewards` + verifiers | notebook ready (not run) | `EXPERIMENTS/EXP-021-grpo/notebook.ipynb`: starts from TIES/DARE-merged LoRA, curriculum, SecurityVerifier reward, random-reward control |
| O5-2 | **Random-reward control run** (same budget, shuffled rewards) | todo | proves gains come from the verifier signal (EXP-O-PLAN §5-I16) |
| O5-3 | DPO on verified pairs (correct vs failed attempt on the same task) | todo | EXP-O-PLAN §5-I17 |
| O6-1 | Wake-Sleep rounds with forgetting guard | todo | |

## A — OMEGA-AUDIT track (`RESEARCH/EXP-O-AUDIT-PLAN.md`; rollout UAE → KSA → Egypt)

| ID | Task | Status | Evidence / notes |
|---|---|---|---|
| A0-1 | Grounded Research Engine: privacy gate, source tiers, SSRF-safe fetch, injection flags, evidence support, cross-source consensus, grounding gate, pipeline | done v0.1 | `omega_g/research/*`; `tests/omega_g/test_og_research.py` |
| A0-2 | Audit engines: account classification (EN/AR, memory, abstention), TB → statements with invariants, ratios/variances/materiality, Benford + journal-entry tests | done v0.1 | `omega_g/audit/*`; `tests/omega_g/test_og_audit.py` |
| A0-3 | Jurisdiction packs AE/SA/EG with per-fact status and sources | done v0.1 | `omega_g/jurisdictions.py`; UAE VAT rate deliberately `to_verify` |
| A1-1 | Tool contracts for the audit program's own engines (JSON in/out, errors, permissions) | todo | needs the engine list from the owner; design the adapter interface meanwhile |
| A2-1 | Synthetic trial-balance generator (EN/AR account names, ambiguous accounts, planted errors) | todo | feeds CLASSIFY and FS-BUILD |
| A2-2 | OMEGA-AUDIT-v1 sealed benchmark (CLASSIFY, FS-BUILD, ANALYTICS, RESEARCH-QA, REPORT, FORENSICS, INJECTION) | doing (machine B) | RESEARCH-QA mini benchmark v0.1 ready: `omega_g/research_qa_bench.py` + CLI `research-qa`, 6/6 verdict checks (confirmed/conflict/insufficient); full 150/jurisdiction sealed set pending |
| A3-1 | Self-hosted SearXNG + `SearxngProvider` live test | todo | zero cost; enable JSON output |
| A3-2 | Verify every UAE `to_verify` fact live (VAT rate, framework, weekend, currency) and re-read full pages of secondary facts | todo | update `jurisdictions.py` with URL + date |
| A3-3 | Offline UAE regulation pack (official pages, licence-checked) for `StaticSearchProvider` | todo | |
| A3-4 | Semantic entailment check by the model on top of `supports` (can only reject, never admit) | todo | |
| A4-1 | Report templates EN/AR (audit findings, financial analysis, management letter) with `[n]`/`[T#]` citations | done v0.1 (machine B) | `omega_g/report.py`: outline → per-claim grounding+NPV gate → assembly; 2 tests; templates EN/AR still todo |
| A5-1 | Audit trajectories in the forge (classification-with-research, FS build, analysis, cited report, abstention, injection resistance) | todo | |
| A6-1 | DPO pairs from auditor corrections (`ClassificationMemory` → pairs) | todo | |
| A7-1 | Hash-chained decision log (defect #5) + auditor approve/reject loop | todo | mandatory for audit use |
| A8-1 | KSA pack and benchmark slice, then Egypt | todo | after UAE gates pass |

## O7–O8 — Compression, speed, runtime (EXP-023…024)

| ID | Task | Status | Evidence / notes |
|---|---|---|---|
| O7-1 | Task-Verified Quantization (TVQ) search over per-tensor types | todo | |
| O7-2 | Weight merging experiments (TIES/DARE across E2B fine-tunes) | todo | `omega_g/merge.py` done for in-memory dicts; streaming safetensors merge todo |
| O7-3 | Speed stack ablations (KV q8_0, prompt cache, grammar tool calls, n-gram speculation) | todo | kill any component at ≤ 1.0× |
| O8-1 | Runtime: llama-server + OMEGA tools + NPV gate + verify loop | todo | |
| O8-2 | Extend EXP-015 release matrix with every EXP-O claim | todo | |
