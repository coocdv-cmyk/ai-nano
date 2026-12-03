# Sources, hashes, and provenance

This file records where the 2026 Riemann Hypothesis formal proof came from and what was
verified. It is a provenance register, not a proof.

## Primary record

| Item | Value |
|---|---|
| Announcement | Levent Alpöge, 2026-11-20, <https://alpo.ge/remark.pdf> |
| Announcement SHA-256 | `3fc97784b71ddd44ff8aa0a177e99622a1c61b13cfa843a0989ee4a7a0cfeb8d` |
| Source archive | `https://alpo.ge/lean.tar.gz.part01` … `part14` |
| Joined archive | 239,275,554 bytes, SHA-256 `9631b4f020199e580ba86178cb56c6e9b09f690c2369a80dc4334aa93f49c7fc` |
| Public mirror | <https://github.com/leanprover-community/riemann-hypothesis> |
| Original mirror commit | `40e56bab` (the submitted source exactly as published) |
| Lean | `v4.33.1` (commit `819816b2`) |
| Mathlib | tag `v4.33.1` (commit `0df444a3`) |

## Size of the submission

| Metric | Value |
|---|---|
| `.lean` files | 175,187 |
| Source bytes | 1,030,531,854 |
| Source lines | 17,374,215 (15,531,759 non-blank) |
| `theorem`/`lemma` declarations | 818,755 |
| `def`/`abbrev`/`structure`/`class`/`instance`/`inductive` | 242,067 |

The source has no comments, no `axiom`, no `sorry`, no `admit`, no `native_decide`, no
`implemented_by`, no `extern`, no `unsafe`, no `opaque`, and no `skipKernelTC` according to
the static scan in `verification/static-scan.txt` of the mirror.

## Proof exports

| Item | Value |
|---|---|
| Challenge export (unpacked) | 350,862,970 bytes, SHA-256 `bd484ac9886a96f26b1d9a7a59ebd45b7a70d102c015d4f31f9302bbdd6ab2b9` |
| Solution export (unpacked) | 61,570,595,788 bytes, SHA-256 `5ea74b912147c5c93cc2b6d70cc727cf908df2f62ac6a20480a3fa02f6be244e` |
| Solution export (compressed) | 7,699,933,588 bytes |
| Theorems exported | 5 |

## Verification records

| Record | What it shows |
|---|---|
| <https://math.mit.edu/~drew/grh/> | Andrew Sutherland (MIT): compile, axiom audit, Lean kernel replay, nanoda, con-leche, con-ron, lean4lean, statement comparison |
| <https://mrubinst.github.io/grh-lean-verification/> | Michael Rubinstein (Waterloo): independent compile, axiom audit, kernel replay, nanoda |
| <https://nasqret.github.io/riemann-rev/> | Bartosz Naskręcki: status dashboard, 7-step guide, atlas, 107 declarations |
| <https://leanprover-community.github.io/blog/posts/riemann-hypothesis/> | Joint statement of the Lean and Mathlib communities |
| <https://github.com/Infatoshi/rh-verification-receipts> | Elliot Arledge: independent rebuild and export |
| <https://photos.proofsandreasons.io/wright/alp-replay.json> | Simon DeDeo: full replay of all 175,187 modules |

## What the verification establishes

- The five theorems are stated in Lean against Mathlib's definitions.
- The proof compiles with zero errors.
- The theorems depend only on `propext`, `Classical.choice`, and `Quot.sound`.
- Independent kernels accept the exported proof.
- Comparator-style statement matching confirms that the proved statements are the intended
  RH and GRH statements, not a subtly different theorem.

## What it does not establish

- That the proof is humanly understood or explains *why* RH is true.
- That the mathematical community has refereed and accepted it.
- That the Clay Mathematics Institute has awarded the prize. Its rules require publication
  and about two years of general acceptance.
- That GRH holds for Dedekind zeta functions, Hecke L-functions, or general automorphic
  L-functions. The checked statements cover Dirichlet L-functions only.

## Licence and redistribution

The submission belongs to its author and was published **without a licence**. The public
mirror is for verification only. This repository does **not** include the 17 million lines of
proof source, the 61.57 GB export, or the 7.7 GB compressed export.

`Challenge.lean` in this directory contains the five theorem statements copied from the
official challenge file for local typechecking. The statements use Mathlib's definitions; the
challenge file itself is part of the verification mirror. If you redistribute it, keep this
provenance note and the link to the original.

## Our local checks

`verify_challenge.py` checks the announcement hash and, optionally, the challenge export hash.
It does not download the solution export. The local Lean project (`lean-toolchain`,
`lakefile.toml`) pins the proof's Lean/Mathlib versions so that `Challenge.lean` can be
typechecked against the same Mathlib the proof used.

Full verification on this machine is not possible: it needs roughly 100 GB of RAM and 70 GB of
disk. The machine has 16.8 GB of RAM. The community verification records above are the
evidence for the full proof; our local work is limited to the statement and the map.
