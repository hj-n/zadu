import LCMC.Score
import Mathlib.Data.Finset.Powerset
import Mathlib.Algebra.BigOperators.Ring.Finset

/-! The reference experiment fixes A and draws B uniformly without replacement. -/
namespace LCMC
open Finset TNC
variable {α : Type} [DecidableEq α] {S A : Finset α} {k : ℕ}

private theorem containing (hk : 0 < k) {x : α} (hx : x ∈ S) :
    ((S.powersetCard k).filter (fun B => x ∈ B)).card = (S.card - 1).choose (k - 1) := by
  calc
    _ = ((S.erase x).powersetCard (k - 1)).card := by
      refine card_bij' (fun B _ => B.erase x) (fun C _ => insert x C) ?_ ?_ ?_ ?_
      · intro B hB
        simp only [mem_filter, mem_powersetCard] at hB
        exact mem_powersetCard.mpr ⟨erase_subset_erase x hB.1.1,
          by rw [card_erase_of_mem hB.2, hB.1.2]⟩
      · intro C hC
        rw [mem_powersetCard] at hC
        have hxc : x ∉ C := fun h => (mem_erase.mp (hC.1 h)).1 rfl
        exact mem_filter.mpr ⟨mem_powersetCard.mpr
          ⟨insert_subset hx (hC.1.trans (erase_subset _ _)),
           by rw [card_insert_of_notMem hxc, hC.2]; omega⟩, mem_insert_self _ _⟩
      · intro B hB
        exact insert_erase (mem_filter.mp hB).2
      · intro C hC
        exact erase_insert (fun h => (mem_erase.mp ((mem_powersetCard.mp hC).1 h)).1 rfl)
    _ = _ := by rw [card_powersetCard, card_erase_of_mem hx]

private theorem incidence_sum (hk : 0 < k) (ha : A ⊆ S) (hc : A.card = k) :
    ∑ B ∈ S.powersetCard k, (A ∩ B).card = k * (S.card - 1).choose (k - 1) := by
  calc
    _ = ∑ B ∈ S.powersetCard k, ∑ x ∈ A, if x ∈ B then 1 else 0 := by
      apply sum_congr rfl
      intro B _
      rw [← sum_filter, filter_mem_eq_inter, sum_const, nsmul_eq_mul, Nat.cast_id, mul_one]
    _ = ∑ _x ∈ A, (S.card - 1).choose (k - 1) := by
      rw [sum_comm]
      apply sum_congr rfl
      intro x hx
      rw [← sum_filter, sum_const, nsmul_eq_mul, Nat.cast_id, mul_one, containing hk (ha hx)]
    _ = _ := by rw [sum_const, nsmul_eq_mul, Nat.cast_id, hc]

/-- P1. The expected number of shared IDs is k²/m. -/
theorem expected_overlap (hk : 0 < k) (ha : A ⊆ S) (hc : A.card = k) :
    (∑ B ∈ S.powersetCard k, ((A ∩ B).card : ℚ)) / (S.powersetCard k).card =
      (k : ℚ) ^ 2 / S.card := by
  have hks : k ≤ S.card := hc ▸ card_le_card ha
  have hm := hk.trans_le hks
  have hd : (0 : ℚ) < S.card.choose k := by exact_mod_cast Nat.choose_pos hks
  have hm' : (0 : ℚ) < S.card := by exact_mod_cast hm
  have he := Nat.succ_mul_choose_eq (S.card - 1) (k - 1)
  rw [show (S.card - 1).succ = S.card by omega, show (k - 1).succ = k by omega] at he
  rw [← Nat.cast_sum, incidence_sum hk ha hc, card_powersetCard,
    div_eq_div_iff hd.ne' hm'.ne']
  norm_cast
  rw [mul_right_comm, mul_assoc, he]
  ring

theorem chance_zero (hk : 0 < k) (ha : A ⊆ S) (hc : A.card = k) :
    (∑ B ∈ S.powersetCard k, adjusted S.card k A B) / (S.powersetCard k).card = 0 := by
  have he := expected_overlap hk ha hc
  have hp : (0 : ℚ) < (S.powersetCard k).card := by
    rw [card_powersetCard]
    exact_mod_cast Nat.choose_pos (show k ≤ S.card from hc ▸ card_le_card ha)
  have hk' : (0 : ℚ) < k := by exact_mod_cast hk
  unfold adjusted
  simp only [sum_sub_distrib, sum_const, nsmul_eq_mul, div_eq_mul_inv, ← sum_mul] at he ⊢
  rw [sub_mul, mul_right_comm _ (k : ℚ)⁻¹, he, mul_right_comm _ ((k : ℚ) * _),
    mul_inv_cancel₀ hp.ne', one_mul]
  field_simp
  ring

/-- Average the exact conditional expectations over anchors. -/
theorem global_chance_zero {n : ℕ} (h : Domain n k) (X : Rows n) :
    (mean fun i =>
      let S := univ.erase i
      (∑ B ∈ S.powersetCard k, adjusted (n - 1) k (top k (X i)) B) /
        (S.powersetCard k).card) = 0 := by
  letI : Nonempty (Fin n) := ⟨⟨k, h.lt⟩⟩
  have hz (i : Fin n) := chance_zero h.pos (candidates k (X i)) (top_size h (X i))
  simp only [card_erase_of_mem (mem_univ _), card_univ, Fintype.card_fin] at hz
  simp only [hz, mean_const]

end LCMC
