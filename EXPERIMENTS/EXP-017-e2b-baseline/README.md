# EXP-017 — O1: Gemma 4 E2B baseline (Tier E / Tier S)

**Status:** pre-registered 2026-12-03, machine B. **No measured Gemma number exists yet.**
Programme: `RESEARCH/EXP-O-PLAN.md` §8-O1. Task board: `RESEARCH/EXP-O-BACKLOG.md` O1-1…O1-4.

## 1. Why

Every later EXP-O claim (H1–H8) is a comparison against the **stock** Gemma 4 E2B baseline `B`.
The baseline must be measured before any OMEGA-G checkpoint exists, on the same machine, with the same
harness, quantisation, prompt template and tool condition. Google's published numbers (MMLU-Pro 60.0,
AIME 37.5, LCB 44.0, E2B = 2.3B effective / 5.1B with embeddings, Apache-2.0) are **not** our baseline.

## 2. Hypothesis / gate / kill

- **Hypothesis:** stock `gemma-4-E2B-it` Q4_K_M runs on machine B within the Tier-1 budget and can be
  driven by `omega_g.bench_llamacpp` with reproducible numbers.
- **Gate O1:** `llama-server` starts; `python -m omega_g bench-llamacpp` returns real token counts and
  timings; Tier E matrix (threads 3/4, KV f16/q8_0, ctx 4K/8K, CPU vs Vulkan) recorded in `results.json`
  with machine state, file SHA-256 and tool condition `tools=off, verify=off, k=1`.
- **Kill / fallback:** if Q4_K_M at 8K exceeds 5.5 GB RSS or fails to load, fall back to IQ4_XS or Q3_K_M
  and ctx 4K; record the failure, never hide it. If Vulkan is slower than CPU, record a negative result.

## 3. Downloads (owner approved 2026-12-03)

| Artifact | Source | Bytes | Local path | Manifest |
|---|---|---|---|---|
| llama.cpp official Windows release | `ggml-org/llama.cpp` GitHub Releases | recorded at install | `artifacts/llama.cpp/` | `manifest.json` |
| `gemma-4-E2B-it-Q4_K_M.gguf` | `unsloth/gemma-4-E2B-it-GGUF` (Apache-2.0) | 3,106,738,272 | `artifacts/models/` | `manifest.json` |
| `gemma-4-E2B-it-Q8_0.gguf` (reference) | same | 5,048,352,864 | `artifacts/models/` | `manifest.json` |

No GGUF, safetensors or checkpoint is committed (`.gitignore`). Only SHA-256 manifests and result files are
tracked. License: Gemma 4 is Apache-2.0 per the official model card; the project still needs its own
`LICENSE` + Gemma `NOTICE` (backlog O0-9, owner decision) before any publication.

## 4. Protocol

```bash
python -m omega_g doctor                       # machine state
python -m omega_g bench-llamacpp --url http://127.0.0.1:8080 --n-predict 128
```

Each row records: quant, ctx, threads, KV type, backend, TTFT, decode tok/s, prefill tok/s at 512/4K,
peak RSS, prompt template hash, command, machine, and a Clopper-Pearson/Wilson interval where a rate is
reported (`python -m omega_g stats --k K --n N`).

## 5. Honesty rules

- Numbers from Google's model card are quoted only as Google's numbers, never as our measurements.
- A verifier infra failure (`failed=999`, `infra_error`) is excluded, not scored as a model failure.
- Negative/null results are kept in `results.json`.
- No "stronger than" claim without the full `EXP-O-PLAN` §6.3 comparison table including tools/verify/k.
