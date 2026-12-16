import ND.Score

/-! P1. Bounds at any valid common neighborhood size. -/
namespace ND
open Finset TNC
open LCMC (Rows Domain candidates top_size)
variable {n k : ℕ}

def cap (mode : Mode) (n k : ℕ) :=
  match mode with
  | .directed => min k (n - 2)
  | .undirected => n - 2

def width (mode : Mode) (n k : ℕ) := cap mode n k - (2 * k - n)

noncomputable def upper (mode : Mode) (n k : ℕ) : ℝ :=
  Real.sqrt (n * (n - 1 : ℕ) : ℝ) * ((width mode n k : ℝ) / k)

theorem contains_top (mode : Mode) (k : ℕ) (X : Rows n) (i : Fin n) :
    top k (X i) ⊆ neighbors mode k X i := by
  cases mode
  · exact Subset.rfl
  · exact subset_union_left

theorem no_self (mode : Mode) (k : ℕ) (X : Rows n) (i : Fin n) :
    i ∉ neighbors mode k X i := by
  have hi : i ∉ top k (X i) := fun h => (mem_erase.mp (candidates k (X i) h)).1 rfl
  cases mode <;> simp only [neighbors, mem_union, mem_filter, hi, and_false, or_self, not_false_eq_true]

theorem count_range (mode : Mode) (h : Domain n k) (X : Rows n) {i j : Fin n} (hne : i ≠ j) :
    2 * k - n ≤ counts mode k X i j ∧ counts mode k X i j ≤ cap mode n k := by
  let A := neighbors mode k X i
  let B := neighbors mode k X j
  have ha : k ≤ A.card := (top_size h (X i)).symm.le.trans (card_le_card (contains_top mode k X i))
  have hb : k ≤ B.card := (top_size h (X j)).symm.le.trans (card_le_card (contains_top mode k X j))
  have hu := card_le_univ (A ∪ B)
  rw [Fintype.card_fin] at hu
  have hs := card_union_add_card_inter A B
  have sub : A ∩ B ⊆ (univ.erase i).erase j := by
    intro l hl
    obtain ⟨hl₁, hl₂⟩ := mem_inter.mp hl
    exact mem_erase.mpr ⟨fun e => no_self mode k X j (by subst l; exact hl₂),
      mem_erase.mpr ⟨fun e => no_self mode k X i (by subst l; exact hl₁), mem_univ _⟩⟩
  have hc := card_le_card sub
  rw [card_erase_of_mem (by simp [hne.symm] : j ∈ univ.erase i),
    card_erase_of_mem (mem_univ i), card_univ, Fintype.card_fin] at hc
  rw [counts, if_neg hne]
  change 2 * k - n ≤ (A ∩ B).card ∧ (A ∩ B).card ≤ cap mode n k
  refine ⟨by omega, ?_⟩
  cases mode
  · exact le_min ((card_le_card inter_subset_left).trans (top_size h (X i)).le) hc
  · exact hc

private theorem energy_bound (mode : Mode) (h : Domain n k) (X Y : Rows n) :
    energy (similarity mode k X) (similarity mode k Y) ≤
      (n : ℚ) * ↑(n - 1 : ℕ) * ((width mode n k : ℚ) / k) ^ 2 := by
  have hk : (0 : ℚ) < k := by exact_mod_cast h.pos
  let b := (width mode n k : ℚ) / k
  let f := fun i j => (max (similarity mode k X i j - similarity mode k Y i j) 0) ^ 2
  have row (i : Fin n) : ∑ j, f i j ≤ ↑(n - 1 : ℕ) * b ^ 2 := by
    rw [← sum_erase_add _ _ (mem_univ i), show f i i = 0 by simp [f, similarity, counts], add_zero]
    calc
      _ ≤ ∑ _j ∈ univ.erase i, b ^ 2 := by
        apply sum_le_sum
        intro j hj
        have hne := (mem_erase.mp hj).1.symm
        have ha := (count_range mode h X hne).2
        have hb := (count_range mode h Y hne).1
        have hm : counts mode k X i j ≤ width mode n k + counts mode k Y i j := by
          unfold width
          omega
        apply pow_le_pow_left₀ (le_max_right _ _) _ 2
        apply max_le _ (div_nonneg (Nat.cast_nonneg _) hk.le)
        unfold similarity
        rw [← sub_div, div_le_div_iff_of_pos_right hk, sub_le_iff_le_add]
        exact_mod_cast hm
      _ = _ := by simp [sum_const, nsmul_eq_mul]
  calc
    _ ≤ ∑ _i : Fin n, ↑(n - 1 : ℕ) * b ^ 2 := sum_le_sum fun i _ => row i
    _ = _ := by simp [sum_const, nsmul_eq_mul, b, mul_assoc]

theorem bounds (mode : Mode) (h : Domain n k) (X Y : Rows n) :
    0 ≤ score mode k X Y ∧ score mode k X Y ≤ upper mode n k := by
  refine ⟨Real.sqrt_nonneg _, ?_⟩
  have hs := max_le (energy_bound mode h X Y) (energy_bound mode h Y X)
  unfold score squared upper
  have hb : (0 : ℝ) ≤ (width mode n k : ℝ) / k := by positivity
  rw [← Real.sqrt_sq hb, ← Real.sqrt_mul (by positivity)]
  apply Real.sqrt_le_sqrt
  have hr := (Rat.cast_le (K := ℝ)).mpr hs
  simp only [Rat.cast_mul, Rat.cast_div, Rat.cast_pow, Rat.cast_natCast] at hr
  exact hr

theorem full (mode : Mode) (hn : 1 < n) (X Y : Rows n) :
    score mode (n - 1) X Y = 0 := by
  have hw : width mode n (n - 1) = 0 := by cases mode <;> unfold width cap <;> simp <;> omega
  have hb := bounds mode (show Domain n (n - 1) from ⟨by omega, by omega⟩) X Y
  exact le_antisymm (by simpa [upper, hw] using hb.2) hb.1

end ND
