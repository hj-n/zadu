import Mathlib.Data.Real.Archimedean
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Proc
open Finset
abbrev Point := ℝ × ℝ

/-- Columns of a planar orthogonal matrix. Reflections are allowed. -/
structure Orth where
  a : ℝ
  b : ℝ
  c : ℝ
  d : ℝ
  first : a^2 + c^2 = 1
  second : b^2 + d^2 = 1
  perp : a*b + c*d = 0

def identity : Orth := ⟨1,0,0,1,by norm_num,by norm_num,by norm_num⟩
def applyQ (Q : Orth) (v : Point) : Point :=
  (Q.a*v.1 + Q.b*v.2, Q.c*v.1 + Q.d*v.2)
def normSq (v : Point) := v.1^2 + v.2^2

variable {ι : Type} (x y : ι → Point) (S : Finset ι)

def center (i : ι) : Point :=
  ((x i).1 - (∑ j ∈ S, (x j).1) / S.card,
   (x i).2 - (∑ j ∈ S, (x j).2) / S.card)

def energy := ∑ i ∈ S, normSq (center x S i)

def residual (Q : Orth) :=
  ∑ i ∈ S, normSq (center x S i - applyQ Q (center y S i))

/-- The same original neighbor IDs index both centered configurations. -/
def localScore := sInf (Set.range (residual x y S)) / energy x S

theorem normSq_nn (v : Point) : 0 ≤ normSq v :=
  add_nonneg (sq_nonneg _) (sq_nonneg _)

theorem energy_pos (hx : Function.Injective x) (hS : 1 < S.card) :
    0 < energy x S := by
  obtain ⟨i,hi,j,hj,hij⟩ := one_lt_card.mp hS
  have hn := fun a (_ : a ∈ S) => normSq_nn (center x S a)
  refine lt_of_le_of_ne (sum_nonneg hn) ?_
  intro h
  have hz := (sum_eq_zero_iff_of_nonneg hn).mp h.symm
  have hzero (a : ι) (ha : a ∈ S) : center x S a = 0 := by
    have e := hz a ha
    unfold normSq at e
    ext
    · exact sq_eq_zero_iff.mp (by change (center x S a).1^2 = 0; nlinarith [sq_nonneg (center x S a).2])
    · exact sq_eq_zero_iff.mp (by change (center x S a).2^2 = 0; nlinarith [sq_nonneg (center x S a).1])
  have he := (hzero i hi).trans (hzero j hj).symm
  exact hij (hx (Prod.ext (sub_left_inj.mp (congrArg Prod.fst he))
    (sub_left_inj.mp (congrArg Prod.snd he))))

theorem centered_translation (hS : 0 < S.card) (v : Point)
    (h : ∀ j ∈ S, y j = x j + v) (i : ι) (hi : i ∈ S) :
    center y S i = center x S i := by
  have hc : (S.card : ℝ) ≠ 0 := by exact_mod_cast hS.ne'
  have ha := sum_congr (s₁ := S) rfl (fun j hj => congrArg Prod.fst (h j hj))
  have hb := sum_congr (s₁ := S) rfl (fun j hj => congrArg Prod.snd (h j hj))
  unfold center
  rw [h i hi, ha, hb]
  simp only [Prod.fst_add, Prod.snd_add, sum_add_distrib, sum_const, nsmul_eq_mul]
  ext <;> dsimp <;> field_simp <;> ring

/-- Identity attains the minimum, even if the neighborhood is collinear. -/
theorem minimum_zero (h : ∀ i ∈ S, center y S i = center x S i) :
    IsLeast (Set.range (residual x y S)) 0 := by
  constructor
  · refine ⟨identity, sum_eq_zero fun i hi => ?_⟩
    rw [h i hi]
    simp [applyQ, identity, normSq]
  · rintro _ ⟨Q,rfl⟩
    exact sum_nonneg fun _ _ => normSq_nn _

theorem translated (hx : Function.Injective x) (hS : 1 < S.card) (v : Point)
    (h : ∀ i ∈ S, y i = x i + v) :
    0 < energy x S ∧ localScore x y S = 0 := by
  have hl := minimum_zero x y S (centered_translation x y S (by omega) v h)
  exact ⟨energy_pos x S hx hS, by rw [localScore, hl.csInf_eq, zero_div]⟩

end Proc
