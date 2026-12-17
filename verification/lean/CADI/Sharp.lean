import CADI.Bounds

noncomputable section
namespace CADI
open Finset
variable {m : ℕ}

def sign (s : Finset (Fin m)) (i : Fin m) : ℝ := if i ∈ s then -1 else 1

theorem sign_sq (s : Finset (Fin m)) (i : Fin m) : sign s i ^ 2 = 1 := by
  unfold sign
  split <;> norm_num

def line (s : Finset (Fin m)) (i : Fin m) : Ray (Fin 1) where
  v _ := sign s i
  unit := by simp [sign_sq]

theorem balance (s : Finset (Fin m)) (hs : s.card = m / 2) :
    ∑ i, sign s i = gap m := by
  have he (i : Fin m) : sign s i = 1 - 2 * (if i ∈ s then (1:ℝ) else 0) := by
    unfold sign
    split <;> norm_num
  simp only [he, sum_sub_distrib, ← mul_sum, sum_boole, sum_const, card_univ,
    Fintype.card_fin, nsmul_eq_mul, mul_one]
  simp [hs, gap]

theorem attained (s : Finset (Fin m)) (hs : s.card = m / 2) :
    score (line ∅) (line s) = ceiling m := by
  have he (i j : Fin m) :
      (cosine (line ∅ i) (line ∅ j) - cosine (line s i) (line s j))^2 =
        2 - 2 * (sign s i * sign s j) := by
    have h : (sign s i * sign s j)^2 = 1 := by rw [mul_pow, sign_sq, sign_sq, one_mul]
    have h0 (l : Fin m) : sign ∅ l = 1 := by simp [sign]
    simp [cosine, line, h0]
    nlinarith
  rw [score, loss, ceiling_eq]
  simp only [he, sum_sub_distrib, ← mul_sum, ← sum_mul, balance s hs,
    sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- Sharp range for one anchor and one target class in arbitrary finite
dimensions. The two extremizers need just one real coordinate. -/
theorem sharp (m : ℕ) (hm : 2 ≤ m) :
    (∀ (d e : ℕ) (x : Fin m → Ray (Fin d)) (y : Fin m → Ray (Fin e)),
      0 ≤ score x y ∧ score x y ≤ ceiling m) ∧
    ∃ s : Finset (Fin m), s.card = m / 2 ∧
      score (line (∅ : Finset (Fin m))) (line ∅) = 0 ∧
      score (line ∅) (line s) = ceiling m := by
  obtain ⟨s, _, hs⟩ := exists_subset_card_eq
    (show m / 2 ≤ (univ : Finset (Fin m)).card by simp; omega)
  exact ⟨fun _ _ x y => bounds hm x y, s, hs, by simp [score, loss], attained s hs⟩

end CADI
