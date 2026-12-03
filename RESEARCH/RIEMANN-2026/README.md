# RIEMANN-2026 — proof map and local statement verification

**Status:** research dossier. This directory does **not** contain a proof of the Riemann
Hypothesis and does **not** claim one. It records the formal proof announced on 2026-11-20,
maps its structure, and checks the parts that can be checked on this machine.

## What happened

On **2026-11-20**, Levent Alpöge announced a proof of the **Riemann Hypothesis** and of the
**Generalized Riemann Hypothesis for Dirichlet L-functions**, developed with Anthropic's Claude
and released as a formal proof in **Lean 4**.

The release is not a conventional paper. It is a Lean library:

| Item | Value |
|---|---|
| Lean modules | **175,187** |
| Source lines | **17,374,215** (15,531,759 non-blank) |
| Source size | **1,030,531,854 bytes** |
| Proof export | **61,570,595,788 bytes** (7.7 GB compressed) |
| Theorems exported | **5** |
| Axioms used | `propext`, `Classical.choice`, `Quot.sound` only |
| Build pins | Lean `v4.33.1`, Mathlib `0df444a3` |

Community verification (as of 2026-11-21/22):

- Lean kernel replay: **175,187 / 175,187 modules accepted**.
- Independent Rust kernel **nanoda**: **1,484,729 declarations accepted**.
- **con-leche** and **con-ron**: accepted the full export; `--compare` matched all five
  theorems against an independently written challenge.
- **lean4lean**: all modules passed.
- Statement comparison: all five theorems match Mathlib's `RiemannHypothesis` and the
  formal-conjectures GRH statement.

The Lean/Mathlib communities published a joint statement certifying the statement and the
proof. This is machine verification, not mathematical refereeing: the human-readable argument
has not yet been written up or refereed, and the Clay Mathematics Institute still lists the
problem as open (its rules require publication plus about two years of community scrutiny).

## Scope — what the five theorems say

1. **RH:** every zero of `riemannZeta` other than the trivial zeros `-2, -4, -6, ...` and the
   pole convention at `s = 1` has real part `1/2`.
2. **GRH, non-vanishing right of the line:** for every modulus `N ≥ 1` and every Dirichlet
   character `χ` mod `N`, `L(χ, s) ≠ 0` whenever `Re s > 1/2` (except the principal character
   at its pole `s = 1`).
3. **GRH, critical strip:** every zero of `L(χ, s)` with `0 < Re s < 1` has `Re s = 1/2`.
4. The same for **primitive** characters.
5. The RH statement written out without Mathlib's `RiemannHypothesis` abbreviation.

**Not covered:** Dedekind zeta functions, Hecke L-functions, and automorphic L-functions in
general. The author says he expects the method to extend to the Extended Riemann Hypothesis
with more time; that extension is not part of the checked release.

## What this directory contains

| File | Purpose |
|---|---|
| `Challenge.lean` | the five theorem statements, exactly as in the official challenge; used to typecheck the statement locally against Mathlib |
| `lean-toolchain`, `lakefile.toml` | minimal Lake project pinned to the proof's Lean/Mathlib versions |
| `verify_challenge.py` | verifies the announcement and archive hashes, compares our statements with the official file, and optionally checks the challenge export; does not download the 61 GB proof by default |
| `check_local.ps1` | one-command local setup: installs the pinned toolchain via Elan, fetches Mathlib and its cache, then typechecks the five statements |
| `PROOF-MAP-AR.md` | Arabic map of the proof: the five-step route, the logical skeleton, the paper's table of contents, and what is proved vs. quoted |
| `SOURCES.md` | links, hashes, provenance, and licence notes |

## What this directory does **not** do

- It does not verify the full 61.57 GB proof. That needs roughly **100 GB of RAM**,
  **70 GB of disk**, and hours of compute; this machine has 16.8 GB of RAM.
- It does not claim the proof is mathematically understood. A kernel check establishes
  logical validity from the axioms, not explanation or referee approval.
- It does not redistribute the proof source. The submission belongs to its author and was
  published without a licence; the public mirror is for verification only.

## Quick start

```bash
# 1. Verify the announcement and archive metadata (small downloads).
python RESEARCH/RIEMANN-2026/verify_challenge.py --all-small

# 2. Optionally download the 47 MB challenge export and verify its hash.
python RESEARCH/RIEMANN-2026/verify_challenge.py --check-challenge

# 3. With Lean installed, fetch Mathlib and typecheck the five statements.
#    This checks the statement, not the proof.
lake exe cache get
lake env lean Challenge.lean
```

Expected output of step 3: the five `theorem ... := by sorry` declarations elaborate against
Mathlib. `sorry` is deliberate in a challenge file: it states the targets without proving them.

On Windows the whole of step 3 is wrapped by `check_local.ps1`.

## What was checked locally

| Check | Result |
|---|---|
| Announcement PDF SHA-256 | `3fc97784…0cfeb8d`, matches the published value |
| Local `Challenge.lean` vs. official `src/Challenge.lean` | **identical** after stripping comments and blank lines |
| Five statements elaborate against Mathlib at the pinned revision | see `VERIFICATION.md` |
| Full 61.57 GB proof replay | not possible on this machine (16.8 GB RAM) |

## The honest bottom line

The Riemann Hypothesis is no longer an open problem in the sense of "no known proof": there is
a machine-checked formal proof. It is still open in the sociological sense: no human-readable
proof, no refereeing, no Clay acceptance. The interesting work now is **understanding,
verifying, explaining, and extending** the proof — not re-proving it from scratch.

## Sources

See `SOURCES.md`. Primary sources:

- Announcement: <https://alpo.ge/remark.pdf>
- Verification mirror: <https://github.com/leanprover-community/riemann-hypothesis>
- MIT verification record: <https://math.mit.edu/~drew/grh/>
- Independent reading project: <https://nasqret.github.io/riemann-rev/>
- Human-readable guide (164 pages): <https://www.math.uwaterloo.ca/~mrubinst/alpoge_claude_grh/>
- Lean community statement: <https://leanprover-community.github.io/blog/posts/riemann-hypothesis/>
