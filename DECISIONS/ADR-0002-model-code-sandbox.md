# ADR-0002 — Sandbox for model-written code

**Date:** 2026-12-03 · **Status:** accepted (owner decision)

## Context
`omega_g` O3/O5 executes code written by a model. `omega_nano` `shell.run` is an allowlist, not an OS sandbox
(defect #4). The project rule says model-written code must never run in the real workspace.

## Decision
1. **Kaggle / Colab:** run in the disposable VM; per-run temp directory, timeout, no secrets in the environment.
2. **Local Windows machine B:** if WSL2 or Docker is available, use it. Otherwise use a **Windows Job Object** with
   a memory limit, kill-on-close, a temporary isolated folder and a scrubbed environment. Never execute generated
   code against the real workspace.
3. Verifier failures (`failed=999`, `infra_error`) are excluded from scoring, never counted as model failures.

## Consequences
- O3/O5 can run reproducibly without weakening the honesty rule.
- `shell.run` remains a product-level decision for autonomous editing of the real workspace; unchanged here.
