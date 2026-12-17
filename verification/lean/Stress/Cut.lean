import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Max
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

noncomputable section
namespace Stress
open Finset
variable {n : ℕ}
abbrev Matrix (n : ℕ) := Fin n → Fin n → ℝ

/-- A finite pseudometric. Different observations may coincide. -/
structure Space (n : ℕ) where
  d : Matrix n
  nn : ∀ i j, 0 ≤ d i j
  diag : ∀ i, d i i = 0
  sym : ∀ i j, d i j = d j i
  tri : ∀ i j k, d i j ≤ d i k + d k j

def box (d : Matrix n) (A B : Finset (Fin n)) := ∑ i ∈ A, ∑ j ∈ B, d i j
def total (d : Matrix n) := box d univ univ
def mass (x : Space n) := total x.d
def dot (x y : Space n) := total fun i j => x.d i j * y.d i j
def energy (x : Space n) := dot x x

theorem total_le {d e : Matrix n} (h : ∀ i j, d i j ≤ e i j) :
    total d ≤ total e := by
  unfold total box
  exact sum_le_sum fun i _ => sum_le_sum fun j _ => h i j

theorem box_swap (x : Space n) (A B : Finset (Fin n)) :
    box x.d A B = box x.d B A := by
  unfold box
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => x.sym i j

theorem split (d : Matrix n) (A B : Finset (Fin n)) (hd : Disjoint A B)
    (hu : A ∪ B = univ) :
    total d = box d A A + box d A B + (box d B A + box d B B) := by
  unfold total box
  rw [← hu, sum_union hd]
  simp only [sum_union hd, sum_add_distrib]

/-- Route all within-A pairs through one point of B. Remove the diagonal
before applying the triangle inequality to retain the factor |A| − 1. -/
theorem inside (x : Space n) (A B : Finset (Fin n)) (ha : A.Nonempty)
    (hb : B.Nonempty) :
    box x.d A A ≤ 2 * (A.card - (1:ℝ)) * box x.d A B := by
  obtain ⟨b,hb⟩ := hb
  have hh : box x.d A A ≤ ∑ i ∈ A, ∑ j ∈ A,
      (x.d i b + x.d j b - if i = j then 2*x.d i b else 0) := by
    refine sum_le_sum fun i _ => sum_le_sum fun j _ => ?_
    by_cases h : i = j
    · subst j
      rw [x.diag, if_pos rfl]
      linarith
    · rw [if_neg h, sub_zero, x.sym j b]
      exact x.tri i j b
  have hc : (1:ℝ) ≤ A.card := by exact_mod_cast card_pos.mpr ha
  have he : (∑ i ∈ A, x.d i b) ≤ box x.d A B :=
    sum_le_sum fun i _ => single_le_sum (f := x.d i) (fun j _ => x.nn i j) hb
  apply hh.trans
  apply le_trans _ (mul_le_mul_of_nonneg_left he
    (show 0 ≤ 2 * (A.card - (1:ℝ)) by linarith))
  simp [sum_sub_distrib, sum_add_distrib, sum_const, nsmul_eq_mul, ← mul_sum]
  ring_nf
  exact le_rfl

def mark (A : Finset (Fin n)) (i : Fin n) : ℝ := if i ∈ A then 1 else 0
def variation (x : Space n) (f : Fin n → ℝ) :=
  total fun i j => |f i - f j| * x.d i j

theorem constant_box (x : Space n) (f : Fin n → ℝ) (A B : Finset (Fin n))
    (a b : ℝ) (ha : ∀ i ∈ A, f i = a) (hb : ∀ j ∈ B, f j = b) :
    box (fun i j => |f i - f j| * x.d i j) A B = |a-b| * box x.d A B := by
  unfold box
  simp only [mul_sum]
  refine sum_congr rfl fun i hi => sum_congr rfl fun j hj => ?_
  rw [ha i hi, hb j hj]

theorem cut (x : Space n) (A : Finset (Fin n)) (ha : A.Nonempty)
    (hb : Aᶜ.Nonempty) :
    mass x ≤ ((n:ℝ)-1) * variation x (mark A) := by
  have hd := disjoint_compl_right (a := A)
  have hu : A ∪ Aᶜ = univ := by simp
  have hv : variation x (mark A) = 2 * box x.d A Aᶜ := by
    unfold variation
    rw [split _ _ _ hd hu]
    have h₁ : ∀ i ∈ A, mark A i = 1 := fun i hi => if_pos hi
    have h₂ : ∀ i ∈ Aᶜ, mark A i = 0 := fun i hi => if_neg (mem_compl.mp hi)
    rw [constant_box x _ _ _ _ _ h₁ h₁, constant_box x _ _ _ _ _ h₁ h₂,
        constant_box x _ _ _ _ _ h₂ h₁, constant_box x _ _ _ _ _ h₂ h₂, box_swap x Aᶜ A]
    norm_num
    ring
  have hc : (A.card : ℝ) + (Aᶜ.card : ℝ) = n := by
    exact_mod_cast (show A.card + Aᶜ.card = n by rw [← card_union_of_disjoint hd, hu]; simp)
  have h₁ := inside x A Aᶜ ha hb
  have h₂ := inside x Aᶜ A hb ha
  rw [box_swap x Aᶜ A] at h₂
  rw [mass, split _ _ _ hd hu, box_swap x Aᶜ A, hv]
  nlinarith [congrArg (· * box x.d A Aᶜ) hc]

end Stress
