import ND.One

/-! A one-dimensional maximizer for every n ≥ 2, including odd n. -/
namespace ND
open Finset TNC
open LCMC (Rows Domain byIndex candidates)
variable {n : ℕ} {i j l : Fin n}

/-- Absolute distance on a line of nonnegative integer coordinates. -/
def line (z : Fin n → ℕ) : Matrix n ℕ := fun i j => (z i - z j) + (z j - z i)

theorem line_symm (z : Fin n → ℕ) : SymmDist (line z) := fun _ _ => Nat.add_comm _ _

def paired (i : Fin n) := (n - 1 - i.val) / 2

def star (n : ℕ) := byIndex (line (fun _ : Fin n => 0))
def pairs (n : ℕ) := byIndex (line (paired (n := n)))

private theorem star_leaf (mode : Mode) (z : Fin n) (hz : z.val = 0) (hi : i ≠ z) :
    z ∈ neighbors mode 1 (star n) i := by
  apply contains_top
  apply (first_iff hi.symm).mpr
  intro l _ hl
  exact Or.inr ⟨rfl, by omega⟩

private theorem mate (hi : 0 < i.val) : ∃ j : Fin n, j ≠ i ∧ paired j = paired i := by
  by_cases h : (n - 1 - i.val) % 2 = 0
  · exact ⟨⟨i.val - 1, by omega⟩, by simp only [paired, Ne, Fin.ext_iff]; omega⟩
  · exact ⟨⟨i.val + 1, by omega⟩, by simp only [paired, Ne, Fin.ext_iff]; omega⟩

private theorem same_pair (hi : 0 < i.val) (hj : j ∈ top 1 (pairs n i)) :
    paired i = paired j := by
  have hji := (mem_erase.mp (candidates _ _ hj)).1
  obtain ⟨l, hli, hl⟩ := mate hi
  by_cases hlj : l = j
  · exact hlj ▸ hl.symm
  have hh := (first_iff (d := line paired) hji).mp hj l hli hlj
  unfold line at hh
  omega

private theorem first_row (hi : i.val = 0) (hj : j ∈ top 1 (pairs n i)) : j.val = 1 := by
  have hji := (mem_erase.mp (candidates _ _ hj)).1
  by_contra he
  let l : Fin n := ⟨1, by omega⟩
  have hh := (first_iff (d := line paired) hji).mp hj l (by simp only [Ne, Fin.ext_iff, l]; omega) (by simp only [Ne, Fin.ext_iff, l]; omega)
  simp only [l, line, paired, Fin.lt_def] at hh
  omega

private theorem pair_edge (hi : 0 < i.val) (hj : j ∈ unionRow (pairs n) i) :
    (j.val = 0 ∧ i.val = 1) ∨ (0 < j.val ∧ paired i = paired j) := by
  rcases union_iff.mp hj with h | h
  · have hh := same_pair hi h
    by_cases hz : 0 < j.val
    · exact .inr ⟨hz, hh⟩
    unfold paired at hh
    omega
  · by_cases hz : 0 < j.val
    · exact .inr ⟨hz, (same_pair hz h).symm⟩
    · exact .inl ⟨by omega, first_row (by omega) h⟩

private theorem paired_zero (mode : Mode) (hi : 0 < i.val) (hj : 0 < j.val) (hij : i ≠ j) :
    counts mode 1 (pairs n) i j = 0 := by
  rw [counts, if_neg hij, card_eq_zero, ← not_nonempty_iff_eq_empty]
  rintro ⟨l, hl⟩
  have a := in_union mode _ i (mem_inter.mp hl).1
  have b := in_union mode _ j (mem_inter.mp hl).2
  have := distinct a
  have := distinct b
  have ha := pair_edge hi a
  have hb := pair_edge hj b
  unfold paired at ha hb
  omega

private theorem extremal_energy (mode : Mode) (hn : 1 < n) :
    (oneSq n : ℚ) ≤ energy (similarity mode 1 (star n)) (similarity mode 1 (pairs n)) := by
  let z : Fin n := ⟨0, by omega⟩
  let s := univ.erase z
  let f := fun i j => (max (similarity mode 1 (star n) i j -
    similarity mode 1 (pairs n) i j) 0) ^ 2
  have row (i : Fin n) (hi : i ∈ s) : (↑(n - 2 : ℕ) : ℚ) ≤ ∑ j, f i j := by
    have hzi := (mem_erase.mp hi).1
    calc
      _ = ∑ _j ∈ s.erase i, (1 : ℚ) := by
        rw [sum_const, nsmul_eq_mul, mul_one, card_erase_of_mem hi]
        simp [s, Nat.sub_sub]
      _ ≤ ∑ j ∈ s.erase i, f i j := by
        apply sum_le_sum
        intro j hj
        have hji := (mem_erase.mp hj).1
        have hzj := (mem_erase.mp (mem_erase.mp hj).2).1
        have hp : 0 < i.val := by simp only [Ne, Fin.ext_iff, z] at hzi; omega
        have hq : 0 < j.val := by simp only [Ne, Fin.ext_iff, z] at hzj; omega
        have hc : 1 ≤ counts mode 1 (star n) i j := by
          rw [counts, if_neg hji.symm]
          exact card_pos.mpr ⟨z, mem_inter.mpr ⟨star_leaf mode z rfl hzi, star_leaf mode z rfl hzj⟩⟩
        have hr : (1 : ℚ) ≤ counts mode 1 (star n) i j := by exact_mod_cast hc
        simp only [f, similarity, Nat.cast_one, div_one, paired_zero mode hp hq hji.symm,
          Nat.cast_zero, sub_zero]
        exact one_le_pow₀ (hr.trans (le_max_left _ _))
      _ ≤ _ := sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _
  calc
    _ = ∑ _i ∈ s, (↑(n - 2 : ℕ) : ℚ) := by simp [oneSq, s, sum_const, nsmul_eq_mul]
    _ ≤ ∑ i ∈ s, ∑ j, f i j := sum_le_sum row
    _ ≤ _ := sum_le_univ_sum_of_nonneg fun _ => sum_nonneg fun _ _ => sq_nonneg _

theorem one_attained (mode : Mode) (hn : 1 < n) :
    score mode 1 (star n) (pairs n) = Real.sqrt (oneSq n : ℝ) := by
  apply le_antisymm (one_upper mode hn (line_symm _) (line_symm _))
  apply Real.sqrt_le_sqrt
  have he : (oneSq n : ℚ) ≤ squared (similarity mode 1 (star n)) (similarity mode 1 (pairs n)) :=
    (extremal_energy mode hn).trans (le_max_left _ _)
  have hc := (Rat.cast_le (K := ℝ)).mpr he
  rwa [Rat.cast_natCast] at hc

/-- P2. No finite data-independent bound, even for one-dimensional inputs. -/
theorem unbounded (mode : Mode) (B : ℝ) :
    ∃ n : ℕ, 1 < n ∧ B < score mode 1 (star n) (pairs n) := by
  obtain ⟨m, hm⟩ := exists_nat_gt (B ^ 2)
  refine ⟨m + 2, by omega, ?_⟩
  rw [one_attained mode (by omega)]
  apply Real.lt_sqrt_of_sq_lt
  exact hm.trans_le (by exact_mod_cast (show m ≤ oneSq (m + 2) by
    simp [oneSq]; nlinarith))

end ND
