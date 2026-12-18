import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

namespace Topo
abbrev Cell (m : ℕ) := Fin m × Fin m
abbrev Plane := ℤ × ℤ
variable {m : ℕ}

/-- A slightly irregular axis. The quadratic term breaks left/right ties. -/
def axis (m i : ℕ) : ℤ := (m : ℤ)^2 * i + (i : ℤ)^2
def stretch (m : ℕ) : ℤ := (m : ℤ)^3
def X (s : ℤ) (p : Cell m) : Plane := (axis m p.1, s * axis m p.2)
def Y (s : ℤ) (p : Cell m) : Plane := (s * axis m p.1, axis m p.2)
def sq (p q : Plane) := (p.1 - q.1)^2 + (p.2 - q.2)^2
def gap (i j : Fin m) := (axis m i - axis m j)^2

theorem axis_bounds (i : Fin m) : 0 ≤ axis m i ∧ axis m i < stretch m := by
  have hi : (i.val : ℤ) < m := by exact_mod_cast i.isLt
  have he : (i.val : ℤ) + 1 ≤ m := by omega
  unfold axis stretch
  constructor
  · positivity
  · nlinarith [mul_le_mul_of_nonneg_left he (sq_nonneg (m : ℤ)),
      show (i.val : ℤ)^2 < (m : ℤ)^2 by nlinarith]

theorem axis_inj : Function.Injective (fun i : Fin m => axis m i) := by
  intro i j h
  have ha : (0 : ℤ) < m := by have := i.isLt; omega
  have hp : (0 : ℤ) < (m : ℤ)^2 + i.val + j.val := by positivity
  have hz : ((i.val : ℤ) - j.val) * ((m : ℤ)^2 + i.val + j.val) = 0 := by
    unfold axis at h
    linarith
  exact Fin.ext (by exact_mod_cast sub_eq_zero.mp ((mul_eq_zero.mp hz).resolve_right hp.ne'))

/-- Equality of distances on opposite sides would require a three-term progression. -/
theorem midpoint (i j l : Fin m) (h : 2 * axis m i = axis m j + axis m l) :
    j = l := by
  have hj : (j.val : ℤ) < m := by exact_mod_cast j.isLt
  have hl : (l.val : ℤ) < m := by exact_mod_cast l.isLt
  have hm : (0 : ℤ) < m := by omega
  unfold axis at h
  rcases lt_trichotomy (2 * (i.val : ℤ)) (j.val + (l.val : ℤ)) with hlt | he | hgt
  · have hh := mul_pos (sq_pos_of_pos hm) (sub_pos.mpr hlt)
    nlinarith [sq_nonneg ((j.val : ℤ) - l.val),
      mul_nonneg (sub_nonneg.mpr hlt.le) (show (0 : ℤ) ≤ j.val + (l.val : ℤ) + 2*i.val by positivity)]
  · have hh := congrArg (fun t : ℤ => (m : ℤ)^2 * t) he
    have hz : ((j.val : ℤ) - l.val)^2 = 0 := by
      nlinarith [congrArg (fun t : ℤ => t^2) he]
    exact Fin.ext (by exact_mod_cast sub_eq_zero.mp (sq_eq_zero_iff.mp hz))
  · have hd : (1 : ℤ) ≤ 2*(i.val : ℤ) - (j.val + (l.val : ℤ)) := by omega
    have h₁ := mul_le_mul_of_nonneg_left hd (sq_nonneg (m : ℤ))
    have h₂ := mul_le_mul_of_nonneg_left hgt.le hm.le
    nlinarith [mul_le_mul_of_nonneg_left hj.le (Int.natCast_nonneg j.val),
      mul_le_mul_of_nonneg_left hl.le (Int.natCast_nonneg l.val),
      sq_nonneg ((m : ℤ) - 2*i.val), sq_pos_of_pos hm]

theorem gap_inj (i : Fin m) : Function.Injective (gap i) := by
  intro j l h
  rcases sq_eq_sq_iff_eq_or_eq_neg.mp h with he | he
  · apply axis_inj; dsimp; linarith
  · exact midpoint i j l (by linarith)

theorem gap_lt (i j : Fin m) : gap i j < stretch m ^ 2 := by
  have hi := axis_bounds i
  have hj := axis_bounds j
  apply sq_lt_sq.mpr
  rw [abs_of_pos (show 0 < stretch m by linarith)]
  exact abs_lt.mpr ⟨by linarith, by linarith⟩

theorem sq_X (s : ℤ) (p q : Cell m) :
    sq (X s p) (X s q) = gap p.1 q.1 + s^2 * gap p.2 q.2 := by
  simp only [sq, X, gap]
  ring

theorem sq_Y (s : ℤ) (p q : Cell m) :
    sq (Y s p) (Y s q) = sq (X s p.swap) (X s q.swap) := by
  simp [sq, X, Y, add_comm]

/-- Every gap is an integer. A one-unit increase in the vertical squared
gap outweighs the entire horizontal contribution. -/
theorem dominates (p q r : Cell m) (h : gap p.2 q.2 < gap p.2 r.2) :
    sq (X (stretch m) p) (X (stretch m) q) <
    sq (X (stretch m) p) (X (stretch m) r) := by
  rw [sq_X, sq_X]
  have h₁ : gap p.2 q.2 + 1 ≤ gap p.2 r.2 := by omega
  have h₂ : 0 ≤ gap p.1 r.1 := sq_nonneg _
  nlinarith [mul_le_mul_of_nonneg_left h₁ (sq_nonneg (stretch m)), gap_lt p.1 q.1]

theorem no_ties (p : Cell m) :
    Function.Injective (fun q : Cell m => sq (X (stretch m) p) (X (stretch m) q)) := by
  intro q r he
  dsimp only at he
  rcases lt_trichotomy (gap p.2 q.2) (gap p.2 r.2) with h | h | h
  · exact False.elim ((dominates p q r h).ne he)
  · rw [sq_X, sq_X, h] at he
    exact Prod.ext (gap_inj _ (add_right_cancel he)) (gap_inj _ h)
  · exact False.elim ((dominates p r q h).ne he.symm)

end Topo
