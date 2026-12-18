import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace CADI
open Finset

/-- Rounding one coordinate at a time. The square and the deficit cancel
the quadratic term, so one of the endpoints never increases the cost. -/
theorem round_signs {ι : Type} (s : Finset ι) (f : ι → ℝ)
    (hf : ∀ i, (f i)^2 ≤ 1) (a : ℝ) :
    ∃ k : ℕ, (a + 2*k - s.card)^2 ≤
      (a + ∑ i ∈ s, f i)^2 + ∑ i ∈ s, (1 - (f i)^2) := by
  classical
  induction s using Finset.induction_on generalizing a with
  | empty => exact ⟨0, by simp⟩
  | @insert i s hi ih =>
    rw [card_insert_of_notMem hi, Nat.cast_add, Nat.cast_one, sum_insert hi, sum_insert hi]
    by_cases h : 0 ≤ a + ∑ j ∈ s, f j
    · obtain ⟨k,hk⟩ := ih (a - 1)
      refine ⟨k, ?_⟩
      have hl : 0 ≤ f i + 1 := by nlinarith [hf i]
      nlinarith [mul_nonneg h hl]
    · obtain ⟨k,hk⟩ := ih (a + 1)
      refine ⟨k+1, ?_⟩
      rw [Nat.cast_add, Nat.cast_one]
      have hu : f i - 1 ≤ 0 := by nlinarith [hf i]
      nlinarith [mul_nonpos_of_nonpos_of_nonneg (le_of_not_ge h) (neg_nonneg.mpr hu)]

def gap (m : ℕ) : ℝ := m - 2 * ((m / 2 : ℕ) : ℝ)

theorem imbalance (m k : ℕ) : (gap m)^2 ≤ (2*(k:ℝ) - m)^2 := by
  unfold gap
  have h : 2 * (↑(m / 2) : ℝ) ≤ m := by exact_mod_cast (show 2*(m/2) ≤ m by omega)
  rcases le_or_gt k (m/2) with hk | hk
  · have hl : (k : ℝ) ≤ ↑(m/2) := by exact_mod_cast hk
    nlinarith
  · have hl : (m : ℝ) ≤ (k:ℝ) + ↑(m/2) := by
      exact_mod_cast (show m ≤ k + m/2 by omega)
    nlinarith

theorem row {m : ℕ} (f : Fin m → ℝ) (hf : ∀ i, (f i)^2 ≤ 1) :
    gap m ^ 2 ≤ (∑ i, f i)^2 + ∑ i, (1 - (f i)^2) := by
  obtain ⟨k,hk⟩ := round_signs univ f hf 0
  simp only [zero_add, card_univ, Fintype.card_fin] at hk
  exact (imbalance m k).trans hk

end CADI
