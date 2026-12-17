import CADI.Rays

noncomputable section
namespace CADI
open Finset
variable {ι κ : Type} [Fintype ι] [Fintype κ] {m : ℕ}

def deficit (z : Fin m → Ray ι) := ∑ i, ∑ j, (1 - cosine (z i) (z j)^2)

theorem parity_cost (hm : 2 ≤ m) (z : Fin m → Ray ι) :
    2 * gap m ^ 2 ≤ 2 * mass z + deficit z := by
  have hr (i : Fin m) : gap m ^ 2 ≤ mass z + ∑ j, (1 - cosine (z i) (z j)^2) :=
    (row _ (fun j => unit_bound (z i) (z j))).trans (add_le_add (projection z i) le_rfl)
  have hs := sum_le_sum (s := univ) fun i _ => hr i
  simp only [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at hs
  change (m:ℝ) * gap m ^ 2 ≤ (m:ℝ) * mass z + deficit z at hs
  have hn : (2:ℝ) ≤ m := by exact_mod_cast hm
  have hd : 0 ≤ deficit z :=
    sum_nonneg fun i _ => sum_nonneg fun j _ => sub_nonneg.mpr (unit_bound _ _)
  by_cases h : gap m ^ 2 ≤ mass z
  · linarith
  · nlinarith [mul_nonneg (sub_nonneg.mpr hn) (sub_nonneg.mpr (le_of_not_ge h))]

def loss (x : Fin m → Ray ι) (y : Fin m → Ray κ) :=
  ∑ i, ∑ j, (cosine (x i) (x j) - cosine (y i) (y j))^2

/-- All ordered pairs, with a zero diagonal. Each unordered pair occurs twice. -/
def score (x : Fin m → Ray ι) (y : Fin m → Ray κ) :=
  loss x y / (4 * m * ((m:ℝ) - 1))

/-- The ordered sum agrees with the upper-triangle mean of unit losses. -/
theorem unordered (x : Fin m → Ray ι) (y : Fin m → Ray κ) :
    score x y =
      (∑ i, ∑ j, if i < j then (cosine (x i) (x j) - cosine (y i) (y j))^2 / 4 else 0) /
      ((m:ℝ) * ((m:ℝ) - 1) / 2) := by
  let f := fun i j => (cosine (x i) (x j) - cosine (y i) (y j))^2
  let g := fun i j => if i < j then f i j / 4 else 0
  have symm (i j : Fin m) : f i j = f j i := by
    unfold f cosine
    simp only [mul_comm]
  have he (i j : Fin m) : f i j = 4 * (g i j + g j i) := by
    rcases lt_trichotomy i j with h | h | h
    · simp [g, h, not_lt.mpr h.le]
      ring
    · subst j
      simp [g, f, self]
    · simp [g, h, not_lt.mpr h.le, symm i j]
      ring
  have ht : loss x y = 8 * ∑ i, ∑ j, g i j := by
    change ∑ i, ∑ j, f i j = _
    simp only [he, sum_add_distrib, ← mul_sum]
    rw [show (∑ i, ∑ j, g j i) = ∑ i, ∑ j, g i j from sum_comm]
    ring
  rw [score, ht]
  change 8 * (∑ i, ∑ j, g i j) / _ = (∑ i, ∑ j, g i j) / _
  simp only [div_eq_mul_inv, mul_inv_rev, inv_inv]
  ring

theorem loss_bound (hm : 2 ≤ m) (x : Fin m → Ray ι) (y : Fin m → Ray κ) :
    loss x y ≤ 2 * (m:ℝ)^2 - 2 * gap m ^ 2 := by
  let z := fun i => tensor (x i) (y i)
  have he (i j : Fin m) :
      (cosine (x i) (x j) - cosine (y i) (y j))^2 +
      2 * cosine (z i) (z j) + (1 - cosine (z i) (z j)^2) ≤ 2 := by
    unfold z
    rw [product]
    nlinarith [mul_nonneg (sub_nonneg.mpr (unit_bound (x i) (x j)))
      (sub_nonneg.mpr (unit_bound (y i) (y j)))]
  have hs := sum_le_sum (s := univ) fun i _ => sum_le_sum (s := univ) fun j _ => he i j
  simp only [sum_add_distrib, ← mul_sum, sum_const, card_univ, Fintype.card_fin,
    nsmul_eq_mul] at hs
  have hp := parity_cost hm z
  unfold loss
  unfold mass deficit at hp
  linarith

theorem floor_identity (m : ℕ) :
    2 * (m:ℝ)^2 - 2 * gap m ^ 2 = 8 * (↑(m^2 / 4 : ℕ) : ℝ) := by
  have h : m^2 / 4 = m / 2 * (m - m / 2) := by
    have hc : m = 2 * (m/2) ∨ m = 2 * (m/2) + 1 := by omega
    rcases hc with h | h
    · rw [show m - m/2 = m/2 by omega, show m^2 = 4 * (m/2 * (m/2)) by
        conv => lhs; rw [h]
        ring]
      omega
    · rw [show m - m/2 = m/2 + 1 by omega, show m^2 = 4 * (m/2 * (m/2 + 1)) + 1 by
        conv => lhs; rw [h]
        ring]
      omega
  rw [h, Nat.cast_mul, Nat.cast_sub (by omega)]
  unfold gap
  ring

def ceiling (m : ℕ) := (↑(m^2 / 4 : ℕ) : ℝ) / ((m:ℝ) * (m - 1 : ℝ) / 2)

theorem denom (hm : 2 ≤ m) : 0 < 4 * (m:ℝ) * ((m:ℝ) - 1) := by
  have h : (2:ℝ) ≤ m := by exact_mod_cast hm
  have h' : (0:ℝ) < m - 1 := by linarith
  positivity

theorem ceiling_eq (m : ℕ) :
    ceiling m = (2 * (m:ℝ)^2 - 2 * gap m ^ 2) / (4 * m * ((m:ℝ) - 1)) := by
  rw [floor_identity, ceiling]
  simp only [div_eq_mul_inv, mul_inv_rev, inv_inv]
  ring

theorem bounds (hm : 2 ≤ m) (x : Fin m → Ray ι) (y : Fin m → Ray κ) :
    0 ≤ score x y ∧ score x y ≤ ceiling m := by
  rw [score, ceiling_eq]
  exact ⟨div_nonneg (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (denom hm).le,
    div_le_div_of_nonneg_right (loss_bound hm x y) (denom hm).le⟩

end CADI
