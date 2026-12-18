import Stress.Cut

noncomputable section
namespace Stress
open Finset
variable {n : ℕ}

theorem mass_nn (x : Space n) : 0 ≤ mass x := by
  unfold mass total box
  exact sum_nonneg fun i _ => sum_nonneg fun j _ => x.nn i j

theorem dot_nn (x y : Space n) : 0 ≤ dot x y := by
  unfold dot total box
  exact sum_nonneg fun i _ => sum_nonneg fun j _ => mul_nonneg (x.nn i j) (y.nn i j)

theorem dot_sym (x y : Space n) : dot x y = dot y x := by
  unfold dot
  simp only [mul_comm]

theorem mass_pos (x : Space n) (hx : 0 < energy x) : 0 < mass x := by
  by_contra! h
  have he := le_antisymm h (mass_nn x)
  unfold mass total box at he
  have hz := (sum_eq_zero_iff_of_nonneg
    (fun i _ => sum_nonneg fun j _ => x.nn i j)).mp he
  have h0 (i j : Fin n) : x.d i j = 0 :=
    (sum_eq_zero_iff_of_nonneg (fun j _ => x.nn i j)).mp (hz i (mem_univ _)) j (mem_univ _)
  simp [energy, dot, total, box, h0] at hx

def support (f : Fin n → ℝ) := univ.filter fun i => 0 < f i

theorem peel (x : Space n) (f : Fin n → ℝ) (hf : ∀ i, 0 ≤ f i)
    (t : ℝ) (hmin : ∀ i ∈ support f, t ≤ f i) :
    variation x f = variation x (fun i => f i - t * mark (support f) i) +
      t * variation x (mark (support f)) := by
  have he (i j : Fin n) :
      |f i - f j| * x.d i j =
      |(f i - t * mark (support f) i) - (f j - t * mark (support f) j)| * x.d i j +
      t * (|mark (support f) i - mark (support f) j| * x.d i j) := by
    have hu (l : Fin n) (h : l ∉ support f) : f l = 0 := by
      simp [support] at h
      exact le_antisymm h (hf l)
    by_cases hi : i ∈ support f <;> by_cases hj : j ∈ support f
    · simp [mark, hi, hj]
    · have h := hmin i hi
      simp [mark, hi, hj, hu j hj, abs_of_nonneg (hf i), abs_of_nonneg (sub_nonneg.mpr h)]
      ring
    · have h := hmin j hj
      simp [mark, hi, hj, hu i hi, abs_of_nonneg (hf j)]
      rw [abs_of_nonpos (sub_nonpos.mpr h)]
      ring
    · simp [mark, hi, hj]
  unfold variation total box
  simp only [he, sum_add_distrib, mul_sum]

/-- Sum the cut inequality over the positive levels of f. -/
theorem layers (hn : 2 ≤ n) (x : Space n) (a b : Fin n)
    (f : Fin n → ℝ) (hf : ∀ i, 0 ≤ f i) (ha : f a = 0) :
    f b * mass x ≤ ((n:ℝ)-1) * variation x f := by
  have h1 : (0:ℝ) ≤ n-1 := by
    have : (2:ℝ) ≤ n := by exact_mod_cast hn
    linarith
  by_cases hb : b ∈ support f
  · obtain ⟨j,hj,hmin⟩ := exists_min_image (support f) f ⟨b,hb⟩
    have ht := (mem_filter.mp hj).2
    have hcut := cut x (support f) ⟨b,hb⟩ ⟨a,by simp [support, ha]⟩
    let g := fun i => f i - f j * mark (support f) i
    have hg (i : Fin n) : 0 ≤ g i := by
      by_cases hi : i ∈ support f
      · simpa [g,mark,hi] using sub_nonneg.mpr (hmin i hi)
      · simpa [g,mark,hi] using hf i
    have ga : g a = 0 := by simp [g,mark,support,ha]
    have hsub : support g ⊂ support f := by
      refine (ssubset_iff_of_subset ?_).mpr ⟨j,hj,?_⟩
      · intro i hi
        by_contra h
        have hpos := (mem_filter.mp hi).2
        simp [g,mark,h] at hpos
        exact h (mem_filter.mpr ⟨mem_univ _,hpos⟩)
      · intro h
        have hpos := (mem_filter.mp h).2
        simp [g,mark,hj] at hpos
    have ih := layers hn x a b g hg ga
    have gb : g b = f b - f j := by simp [g,mark,hb]
    rw [gb] at ih
    rw [peel x f hf (f j) hmin]
    change _ ≤ _ * (variation x g + _)
    linarith [mul_le_mul_of_nonneg_left hcut ht.le]
  · have hh : f b = 0 := le_antisymm (by simpa [support] using hb) (hf b)
    rw [hh, zero_mul]
    unfold variation total box
    exact mul_nonneg h1 (sum_nonneg fun i _ => sum_nonneg fun j _ =>
      mul_nonneg (abs_nonneg _) (x.nn i j))
termination_by (support f).card
decreasing_by exact card_lt_card hsub

theorem edge (hn : 2 ≤ n) (x y : Space n) (a b : Fin n) :
    x.d a b * mass y ≤ ((n:ℝ)-1) * dot x y := by
  have h2 : (2:ℝ) ≤ n := by exact_mod_cast hn
  apply (layers hn y a b (x.d a) (x.nn a) (x.diag a)).trans
  apply mul_le_mul_of_nonneg_left _ (by linarith)
  apply total_le
  intro i j
  apply mul_le_mul_of_nonneg_right _ (y.nn i j)
  exact abs_sub_le_iff.mpr ⟨by linarith [x.tri a i j, x.sym i j], by linarith [x.tri a j i]⟩

theorem mixed (hn : 2 ≤ n) (x y : Space n) :
    energy x * mass y ≤ ((n:ℝ)-1) * dot x y * mass x := by
  have h := total_le (n := n) (fun i j => mul_le_mul_of_nonneg_left
    (edge hn x y i j) (x.nn i j))
  have hh (f : Matrix n) (c : ℝ) : total f * c = total (fun i j => f i j * c) := by
    simp only [total, box, sum_mul]
  change total (fun i j => x.d i j * x.d i j) * mass y ≤ _ * total x.d
  rw [hh, mul_comm _ (total x.d), hh]
  simpa only [mul_assoc] using h

theorem angle (hn : 2 ≤ n) (x y : Space n) (hx : 0 < energy x) (hy : 0 < energy y) :
    energy x * energy y ≤ ((n:ℝ)-1)^2 * dot x y ^ 2 := by
  have h1 := mixed hn x y
  have h2 := mixed hn y x
  rw [dot_sym y x] at h2
  have h3 := mul_le_mul h1 h2 (mul_nonneg hy.le (mass_nn x))
    ((mul_nonneg hx.le (mass_nn y)).trans h1)
  apply le_of_mul_le_mul_right _ (mul_pos (mass_pos x hx) (mass_pos y hy))
  linarith only [h3]

end Stress
