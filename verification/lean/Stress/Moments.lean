import Stress.Angle

noncomputable section
namespace Stress
open Finset
variable {n : ℕ}

theorem mass_edge (x : Space n) (a b : Fin n) :
    2 * ((n:ℝ)-1) * x.d a b ≤ mass x := by
  by_cases hab : a = b
  · rw [hab, x.diag, mul_zero]; exact mass_nn x
  let A : Finset (Fin n) := {a,b}
  have ha : box x.d A A = 2*x.d a b := by
    simp [box, A, hab, x.diag, x.sym b a, two_mul]
  have hc : ((Aᶜ.card : ℝ)) = n - (2:ℝ) := by
    have hh : A.card + Aᶜ.card = n := by
      rw [← card_union_of_disjoint disjoint_compl_right]; simp
    have he : A.card = 2 := by simp [A,hab]
    have h : (A.card : ℝ) + (Aᶜ.card : ℝ) = n := by exact_mod_cast hh
    rw [he] at h
    norm_num at h
    linarith
  have hb : ((n:ℝ) - 2) * x.d a b ≤ box x.d A Aᶜ := by
    have h : (∑ _j ∈ Aᶜ, x.d a b) ≤ ∑ j ∈ Aᶜ, (x.d a j + x.d b j) := by
      refine sum_le_sum fun j _ => ?_
      rw [x.sym b j]
      exact x.tri a b j
    rw [sum_const, nsmul_eq_mul, hc, sum_add_distrib] at h
    simp [box,A,hab] at h ⊢
    linarith
  have hh : 0 ≤ box x.d Aᶜ Aᶜ := by
    unfold box
    exact sum_nonneg fun i _ => sum_nonneg fun j _ => x.nn i j
  rw [mass, split x.d A Aᶜ disjoint_compl_right (by simp), box_swap x Aᶜ A, ha]
  linarith

theorem moments (x : Space n) :
    2 * ((n:ℝ)-1) * energy x ≤ mass x ^ 2 := by
  have h := total_le (n := n) (fun i j => mul_le_mul_of_nonneg_right
    (mass_edge x i j) (x.nn i j))
  have hh (f : Matrix n) (c : ℝ) : c * total f = total (fun i j => c * f i j) := by
    simp only [total, box, mul_sum]
  change _ * total (fun i j => x.d i j * x.d i j) ≤ mass x ^ 2
  rw [hh, pow_two]
  conv_rhs => rhs; unfold mass
  rw [hh]
  simpa only [mul_assoc] using h

/-- All oriented pairs appear twice relative to the unordered convention.
The diagonal must be excluded from a fitted function, since f(0) may be positive. -/
def off (g : Matrix n) := total fun i j => if i = j then 0 else g i j

theorem off_diag (g : Matrix n) (h : ∀ i, g i i = 0) : off g = total g := by
  have he : (fun i j => if i = j then (0:ℝ) else g i j) = g := by
    funext i j
    by_cases hij : i = j <;> simp [hij,h]
  rw [off,he]

theorem off_const (c : ℝ) :
    off (n := n) (fun _ _ => c) = (n:ℝ)*(n-1 : ℝ)*c := by
  have he (i j : Fin n) : (if i = j then (0:ℝ) else c) =
      c - (if i = j then c else 0) := by split <;> simp
  simp [off, total, box, he, sum_sub_distrib, nsmul_eq_mul]
  ring

theorem off_add (g h : Matrix n) : off (fun i j => g i j + h i j) = off g + off h := by
  have he (i j : Fin n) : (if i = j then (0:ℝ) else g i j + h i j) =
      (if i = j then 0 else g i j) + (if i = j then 0 else h i j) := by split <;> simp
  simp only [off, total, box, he, sum_add_distrib]

theorem off_mul (c : ℝ) (g : Matrix n) : off (fun i j => c * g i j) = c * off g := by
  simp only [off, total, box, mul_sum, mul_ite, mul_zero]

theorem off_mass (x : Space n) : off x.d = mass x := off_diag _ x.diag

theorem off_dot (x y : Space n) :
    off (fun i j => x.d i j * y.d i j) = dot x y :=
  off_diag _ (fun i => by simp [x.diag])

theorem off_energy (x : Space n) :
    off (fun i j => x.d i j ^ 2) = energy x := by
  simp only [pow_two, off_dot, energy]

end Stress
