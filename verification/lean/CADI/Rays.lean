import CADI.Round
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.Prod
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Positivity

noncomputable section
namespace CADI
open Finset
variable {ι κ : Type} [Fintype ι] [Fintype κ] {m : ℕ}

/-- A direction from the anchor, with the length divided out. -/
structure Ray (ι : Type) [Fintype ι] where
  v : ι → ℝ
  unit : ∑ k, v k ^ 2 = 1

def ray (x : ι → ℝ) (hx : 0 < ∑ k, x k ^ 2) : Ray ι where
  v k := x k / Real.sqrt (∑ l, x l ^ 2)
  unit := by
    simp only [div_pow, Real.sq_sqrt hx.le]
    simp only [div_eq_mul_inv, ← sum_mul, mul_inv_cancel₀ hx.ne']

def cosine (x y : Ray ι) := ∑ k, x.v k * y.v k

theorem cosine_ray (x y : ι → ℝ) (hx : 0 < ∑ k, x k ^ 2) (hy : 0 < ∑ k, y k ^ 2) :
    cosine (ray x hx) (ray y hy) =
    (∑ k, x k * y k) / (Real.sqrt (∑ k, x k ^ 2) * Real.sqrt (∑ k, y k ^ 2)) := by
  simp only [cosine, ray, div_mul_div_comm]
  simp only [div_eq_mul_inv, ← sum_mul]

theorem self (x : Ray ι) : cosine x x = 1 := by
  simpa only [cosine, ← sq] using x.unit

theorem unit_bound (x y : Ray ι) : cosine x y ^ 2 ≤ 1 := by
  simpa only [cosine, x.unit, y.unit, one_mul] using
    sum_mul_sq_le_sq_mul_sq univ x.v y.v

def tensor (x : Ray ι) (y : Ray κ) : Ray (ι × κ) where
  v p := x.v p.1 * y.v p.2
  unit := by
    rw [Fintype.sum_prod_type]
    simp only [mul_pow, ← mul_sum, y.unit, mul_one, x.unit]

theorem product (x x' : Ray ι) (y y' : Ray κ) :
    cosine (tensor x y) (tensor x' y') = cosine x x' * cosine y y' := by
  unfold cosine
  rw [Fintype.sum_prod_type, sum_mul]
  refine sum_congr rfl fun k _ => ?_
  rw [mul_sum]
  exact sum_congr rfl fun l _ => mul_mul_mul_comm _ _ _ _

def mass (z : Fin m → Ray ι) := ∑ i, ∑ j, cosine (z i) (z j)

/-- Each row sum is a projection of the sum of all the directions. -/
theorem projection (z : Fin m → Ray ι) (i : Fin m) :
    (∑ j, cosine (z i) (z j))^2 ≤ mass z := by
  let v := fun k => ∑ j, (z j).v k
  have he (l : Fin m) : ∑ j, cosine (z l) (z j) = ∑ k, (z l).v k * v k := by
    unfold cosine v
    rw [sum_comm]
    simp only [mul_sum]
  have hm : mass z = ∑ k, v k ^ 2 := by
    unfold mass
    simp_rw [he]
    rw [sum_comm]
    simp only [← sum_mul, v, sq]
  rw [he, hm]
  simpa only [(z i).unit, one_mul] using sum_mul_sq_le_sq_mul_sq univ (z i).v v

end CADI
