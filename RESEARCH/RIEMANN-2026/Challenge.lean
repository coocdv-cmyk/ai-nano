/-
RIEMANN-2026 — the five theorem statements from the official challenge.

Source: leanprover-community/riemann-hypothesis, `src/Challenge.lean`
        <https://github.com/leanprover-community/riemann-hypothesis/blob/main/src/Challenge.lean>

This file states the targets; it does NOT prove them. The `sorry`s are deliberate: a
challenge file must typecheck without importing any part of the proof. The proof itself is
17 million lines and is not included in this repository.

Pins: Lean v4.33.1, Mathlib 0df444a3 (the versions used by the released proof).
-/
import Mathlib

def RiemannZetaZerosOnLine : Prop :=
  ∀ s : ℂ, riemannZeta s = 0 → (¬∃ n : ℕ, s = -2 * ((n : ℂ) + 1)) → s ≠ 1 → s.re = 1 / 2

def DirichletLNonvanishingRightOfHalf : Prop :=
  ∀ (N : ℕ) [NeZero N] (χ : DirichletCharacter ℂ N) (s : ℂ),
    1 / 2 < s.re → (χ ≠ 1 ∨ s ≠ 1) → DirichletCharacter.LFunction χ s ≠ 0

def DirichletLZerosOnLine : Prop :=
  ∀ (N : ℕ) [NeZero N] (χ : DirichletCharacter ℂ N) (s : ℂ),
    0 < s.re → s.re < 1 → DirichletCharacter.LFunction χ s = 0 → s.re = 1 / 2

def PrimitiveDirichletLZerosOnLine : Prop :=
  ∀ (N : ℕ) [NeZero N] (χ : DirichletCharacter ℂ N), χ.IsPrimitive →
    ∀ s : ℂ, 0 < s.re → s.re < 1 → DirichletCharacter.LFunction χ s = 0 → s.re = 1 / 2

/-- The headline claim, stated with Mathlib's definition only. -/
theorem riemannHypothesis : RiemannHypothesis := by sorry

theorem riemannZeta_eq_zero_re : RiemannZetaZerosOnLine := by sorry

theorem LFunction_ne_zero_of_half_lt_re : DirichletLNonvanishingRightOfHalf := by sorry

theorem LFunction_eq_zero_re : DirichletLZerosOnLine := by sorry

theorem LFunction_eq_zero_re_of_isPrimitive : PrimitiveDirichletLZerosOnLine := by sorry
