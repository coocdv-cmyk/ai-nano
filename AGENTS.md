# AGENTS.md — read this first (any coding agent, any machine)

> للمالك: الملف ده هو "ذاكرة المشروع" لأي موديل بيشتغل على الريبو من أي جهاز. أي وكيل لازم يقراه الأول، وبعده
> `PROJECT-STATE.md` ثم `RESEARCH/EXP-O-PLAN.md` ثم `RESEARCH/EXP-O-BACKLOG.md`.

## 1. What this project is, in one paragraph

OMEGA-NANO is a CPU-first research project with a strict honesty rule: **no capability is claimed unless it was
measured on a named machine, at a stated quality floor, with a reproducible command** (`PROJECT-STATE.md` §10).
Programmes EXP-H…EXP-N built a tested agent control plane (`omega_nano/`), execution-checked verifiers, an AST repair
engine, a sealed benchmark (EXP-009) and a frozen research module (`constructive/`). The **current programme is
EXP-O**: build **OMEGA-G** — Liquid AI **LFM3-1.7B** (1.73B params; LFM Open License v1.0, **not** Apache-2.0;
commercial use needs annual revenue < USD 10M) retrained *inside its weights* with OMEGA's verifiers as the data
filter and the RL reward, then compressed and served on a CPU laptop with 8 GB RAM. **OCRia-nano-1** (8.1M-param
LiteParse document pipeline; modified OpenRAIL-M; **not** weight-merged) handles OCR/layout → structured text +
bounding boxes + provenance before the model. Target: far fewer errors than stock LFM3 on checkable work (code with
tests, math, physics, accounting, auditing), never guessing a number, honest abstention, fast task completion. Zero
cost first; license review before production. Full plan v1.1 remains `RESEARCH/OMEGA-G-MASTER-INSTRUCTIONS.md`; active
base-model change recorded in `RESEARCH/LFM3-OMEGA-G-PLAN.md`.

## 2. Read order

1. `AGENTS.md` (this file) — rules, setup, workflow.
2. `PROJECT-STATE.md` — what is true now, numbers you may quote, open defects.
3. `RESEARCH/EXP-O-PLAN.md` — the full EXP-O design (Arabic, technical terms in English): phases O0–O9, ideas I1–I20,
   Benchmarks v2, pre-registered hypotheses H1–H8, claim rules.
   `RESEARCH/EXP-O-AUDIT-PLAN.md` — **the product target**: an on-device financial-audit assistant for the owner's
   external-audit software (Middle East; UAE first, then KSA, then Egypt) built on the Grounded Research Engine.
4. `RESEARCH/EXP-O-BACKLOG.md` — the task board. **Pick work from here and update it in the same commit.**
5. `omega_g/__init__.py` — map of the EXP-O forge modules.

## 3. Non-negotiable rules

1. Every number = command + `results.json` + machine + tool condition (`tools=on|off`, `verify_loop=on|off`, `k`)
   + confidence interval (`python -m omega_g stats --k K --n N`). Negative results are recorded, never deleted.
2. Never modify `constructive/`, historical results, or `EXPERIMENTS/EXP-009-n0-benchmark/task_suite/v1/` (sealed).
   Changes to `omega_nano/` need a recorded reason (bug fix with test, or an ADR in `DECISIONS/`).
3. Sealed benchmarks never enter training data. Every training shard passes `omega_g.leakcheck` with zero hits.
4. Training examples must pass `omega_g.schema.TrainingExample.validate()` — verdict `pass`, a SHA-256 of the verifier
   log, `leak_check == "clean"`, an allow-listed licence. `accepted_without_execution` stays 0.
5. A verifier infrastructure failure (`failed == 999`, `infra_error`) is **not** a model failure: exclude it.
6. Model-written code runs only in a disposable sandbox (Kaggle/Colab VM, WSL2/Docker), never in the real workspace.
7. No novelty claims ("first", "nobody did this") without a written literature check in `RESEARCH/`.
8. No "stronger/smarter than <model>" without the full comparison table of EXP-O-PLAN §6.3.
9. Downloads of models/binaries, pushes, PRs and publishing need the owner's explicit approval.
10. Never commit secrets, tokens, model weights or GGUF files (`*.gguf`, `*.safetensors`, `*.onnx` are git-ignored).
11. Client audit data never leaves the machine: every outgoing search goes through `omega_g.research.privacy`, and
    no client data is committed (anonymised samples only, with the owner's approval).
12. A `to_verify` jurisdiction fact is never stated as settled; research it live and record source + date.

## 4. Machine setup (do this on every machine before measuring anything)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[fast,brain,dev,forge]"
python -m omega_g doctor        # must report "ready_for_O0_gate": true
```

Why the venv matters: OMEGA-NANO's verifier runs pytest in a sanitised subprocess with `PYTHONNOUSERSITE=1`. On a
Python whose packages live in the user site (Microsoft Store Python), every verifier call fails with
`No module named pytest` and is recorded as `failed=999`. `doctor` detects this.

## 5. Tests

```bash
python -m pytest -q                      # ACTIVE suite only (configured in pyproject testpaths)
python -m pytest tests/omega_g -q        # EXP-O forge modules
```

Do not run the frozen constructive suites (`tests/test_constructive.py`, `tests/test_exp_h.py` … `test_exp_l.py`)
unless the task is about them: they rewrite recorded results under `constructive/` (restore with `git checkout -- .`).

## 6. Multi-machine workflow (GitHub is the shared memory)

- Working branch: **`research/exp-o`**. `master` is updated only through PRs the owner merges.
- Start of session: `git fetch origin && git switch research/exp-o && git pull --rebase`, then
  `python -m omega_g doctor`, then read `RESEARCH/EXP-O-BACKLOG.md`.
- Claim a backlog item by setting its status to `doing (<machine>)` in your first commit; finish it with `done` +
  evidence (test name, `results.json` path, commit) in the commit that completes it.
- Small commits, one backlog item each. Run `python -m pytest -q` before every push. Never force-push.
- End of session: update the backlog, and `PROJECT-STATE.md` if any quotable number or defect changed.
- Large local outputs (GGUF, checkpoints, data shards) live under `artifacts/` (git-ignored) or on the Hugging Face Hub;
  only their manifests (`manifest.json` with SHA-256) are committed.

## 7. Where things are

| Path | What |
|---|---|
| `omega_nano/` | product control plane, verifiers (`brain/verifiers.py`), repair engine (`brain/repair.py`), memory |
| `omega_g/` | EXP-O forge: `npv`, `units`, `physics_tasks`, `ledger`, `ledger_tasks`, `rewards`, `leakcheck`, `schema`, `mutation`, `merge`, `envcheck`, `bench_llamacpp`; CLI `python -m omega_g` |
| `omega_g/research/` | Grounded Research Engine: privacy gate, source tiers, SSRF-safe fetch, evidence, consensus, grounding gate, pipeline |
| `omega_g/audit/` | audit engines: account classification, statements from TB, analytics, forensics |
| `omega_g/jurisdictions.py` | AE/SA/EG fact packs with verification status and sources |
| `tests/omega_g/` | tests for every forge module |
| `EXPERIMENTS/EXP-0NN-*/` | one directory per pre-registered experiment (`README.md`, `run_exp.py`, `results.json`) |
| `RESEARCH/` | plans (`EXP-N-PLAN.md`, `EXP-O-PLAN.md`), backlog, handoffs, research notes |
| `constructive/` | frozen historical research (read-only) |

## 8. CLI quick reference

```bash
python -m omega_g doctor
python -m omega_g gen-ledger  --n 200 --seed 1 --out artifacts/ledger-dev.jsonl
python -m omega_g gen-physics --n 200 --seed 1 --out artifacts/phys-dev.jsonl
python -m omega_g npv --answer "الإجمالي 2793.00" --source "tool> 2793"
python -m omega_g stats --k 6 --n 6
python -m omega_g leakcheck --sealed EXPERIMENTS/EXP-009-n0-benchmark/task_suite/v1 --file artifacts/x.jsonl
python -m omega_g bench-llamacpp --url http://127.0.0.1:8080 --n-predict 128
```

Seeds `>= 1_000_000` are reserved for sealed benchmark builds; development and training use smaller seeds.
