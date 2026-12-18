import TNC.Order

/-! A selected row defines the weights. Swapping two ranks in the other
space improves the objective if the earlier term moves farther from zero
by the full swap distance. This also applies if the later term is outside k. -/
namespace MRRE
open Finset TNC

variable {n k : ℕ} {i : Fin n}

def term (k r s : ℕ) : ℚ :=
  if 0 < r ∧ r ≤ k then |(s : ℚ) - r| / r else 0

def err (k : ℕ) (a b : Row i) : ℚ :=
  ∑ j, term k (a.rank j) (b.rank j)

theorem term_nonneg (k r s : ℕ) : 0 ≤ term k r s := by
  unfold term
  split
  · exact div_nonneg (abs_nonneg _) (Nat.cast_nonneg _)
  · exact le_rfl

/-- P5. The same positive absolute displacement costs more at an earlier rank. -/
theorem rank_sensitivity {r l d : ℕ} (hr : 0 < r) (hl : r < l) (hd : 0 < d) :
    (d : ℚ) / l < (d : ℚ) / r :=
  div_lt_div_of_pos_left (by exact_mod_cast hd) (by exact_mod_cast hr) (by exact_mod_cast hl)

theorem exchange_gain {r l s t : ℕ} (hr : 0 < r) (hk : r ≤ k) (hl : r < l)
    (h : (r ≤ s ∧ s < t) ∨ (s < r ∧ t < s)) :
    term k r s + term k l t < term k r t + term k l s := by
  have hp : (0 : ℚ) < r := by exact_mod_cast hr
  have hrl : (r : ℚ) < l := by exact_mod_cast hl
  have hd : (0 : ℚ) < |(s : ℚ) - t| := by
    apply abs_pos.mpr
    apply sub_ne_zero.mpr
    exact_mod_cast (show s ≠ t by omega)
  have he : |(t : ℚ) - r| = |(s : ℚ) - r| + |(s : ℚ) - t| := by
    rcases h with ⟨h₁,h₂⟩ | ⟨h₁,h₂⟩
    · have h₃ : (r : ℚ) ≤ s := by exact_mod_cast h₁
      have h₄ : (s : ℚ) < t := by exact_mod_cast h₂
      rw [abs_of_nonneg (by linarith : 0 ≤ (t : ℚ) - r),
          abs_of_nonneg (by linarith : 0 ≤ (s : ℚ) - r),
          abs_of_nonpos (by linarith : (s : ℚ) - t ≤ 0)]
      ring
    · have h₃ : (s : ℚ) < r := by exact_mod_cast h₁
      have h₄ : (t : ℚ) < s := by exact_mod_cast h₂
      rw [abs_of_nonpos (by linarith : (t : ℚ) - r ≤ 0),
          abs_of_nonpos (by linarith : (s : ℚ) - r ≤ 0),
          abs_of_nonneg (by linarith : 0 ≤ (s : ℚ) - t)]
      ring
  have hu : term k l t ≤ term k l s + |(s : ℚ) - t| / l := by
    unfold term
    split
    · rw [← add_div]
      apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
      rw [add_comm, abs_sub_comm (s : ℚ) t]
      exact abs_sub_le _ _ _
    · simp only [zero_add]
      exact div_nonneg hd.le (Nat.cast_nonneg _)
  have ht : term k r t = term k r s + |(s : ℚ) - t| / r := by
    simp [term, hr, hk, he, add_div]
  linarith [div_lt_div_of_pos_left hd hp hrl]

def swapRow (b : Row i) (x y : Fin n) (hx : x ≠ i) (hy : y ≠ i) : Row i where
  rank j := b.rank (Equiv.swap x y j)
  self := by rw [Equiv.swap_apply_of_ne_of_ne hx.symm hy.symm, b.self]
  lt _ := b.lt _
  inj := b.inj.comp (Equiv.swap x y).injective

def Best (k : ℕ) (a b : Row i) := ∀ c, err k a c ≤ err k a b

theorem exists_best (k : ℕ) (a : Row i) : ∃ b, Best k a b := by
  classical
  letI : Finite (Row i) := Finite.of_injective
    (fun b j => (⟨b.rank j, b.lt j⟩ : Fin n) : Row i → Fin n → Fin n) (by
      intro b c h
      have e : b.rank = c.rank := funext fun j => congrArg Fin.val (congrFun h j)
      cases b
      cases c
      congr)
  letI := Fintype.ofFinite (Row i)
  have h : (univ : Finset (Row i)).Nonempty := ⟨a, mem_univ _⟩
  obtain ⟨b, _, hb⟩ := exists_mem_eq_sup' h (err k a)
  exact ⟨b, fun c => (le_sup' (err k a) (mem_univ c)).trans hb.le⟩

theorem swap_improves {a b : Row i} (h : Best k a b) {x y : Fin n}
    (hxi : x ≠ i) (hyi : y ≠ i) (hxy : x ≠ y)
    (gain : term k (a.rank x) (b.rank x) + term k (a.rank y) (b.rank y) <
      term k (a.rank x) (b.rank y) + term k (a.rank y) (b.rank x)) : False := by
  let c := swapRow b x y hxi hyi
  have hh := h c
  let f := fun j => term k (a.rank j) (b.rank j)
  let g := fun j => term k (a.rank j) (c.rank j)
  change ∑ j, g j ≤ ∑ j, f j at hh
  have hm : y ∈ univ.erase x := by simp [hxy.symm]
  rw [← add_sum_erase _ g (mem_univ x), ← add_sum_erase _ f (mem_univ x),
      ← add_sum_erase _ g hm, ← add_sum_erase _ f hm] at hh
  have he : ∑ j ∈ (univ.erase x).erase y, g j =
      ∑ j ∈ (univ.erase x).erase y, f j := by
    apply sum_congr rfl
    intro j hj
    simp only [mem_erase, mem_univ, and_true] at hj
    simp [g, f, c, swapRow, Equiv.swap_apply_of_ne_of_ne hj.2 hj.1]
  rw [he, ← add_assoc, ← add_assoc, add_le_add_iff_right] at hh
  simp only [g, f, c, swapRow, Equiv.swap_apply_left, Equiv.swap_apply_right] at hh
  exact gain.not_ge hh

/-- At each selected position a maximizer must take the largest or smallest
remaining rank. The sign of its displacement determines which one. -/
theorem extreme {a b : Row i} (h : Best k a b) {x y : Fin n}
    (hx : 0 < a.rank x) (hk : a.rank x ≤ k) (hy : a.rank x < a.rank y) :
    (a.rank x ≤ b.rank x → b.rank y < b.rank x) ∧
    (b.rank x < a.rank x → b.rank x < b.rank y) := by
  have hxi : x ≠ i := by rintro rfl; simp [a.self] at hx
  have hyi : y ≠ i := by rintro rfl; simp [a.self] at hy
  have hxy : x ≠ y := by rintro rfl; omega
  have hne : b.rank x ≠ b.rank y := fun eq => hxy (b.inj eq)
  have bad : ¬ ((a.rank x ≤ b.rank x ∧ b.rank x < b.rank y) ∨
      (b.rank x < a.rank x ∧ b.rank y < b.rank x)) := by
    intro ht
    exact swap_improves h hxi hyi hxy (exchange_gain hx hk hy ht)
  omega

end MRRE
