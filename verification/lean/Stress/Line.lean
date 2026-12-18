import Stress.Bounds

noncomputable section
namespace Stress
open Finset
variable {n : ℕ}

def line (u : Fin n → ℝ) : Space n where
  d i j := |u i - u j|
  nn _ _ := abs_nonneg _
  diag _ := by simp
  sym _ _ := abs_sub_comm _ _
  tri _ _ _ := abs_sub_le _ _ _

def spike (a : Fin n) (t : ℝ) := line fun i => if i = a then t else 0
def star (a : Fin n) := spike a 1

theorem binary (a i j : Fin n) : (star a).d i j = 0 ∨ (star a).d i j = 1 := by
  by_cases hi : i = a <;> by_cases hj : j = a <;> simp [star,spike,line,hi,hj]

theorem star_mass (a : Fin n) : mass (star a) = 2*((n:ℝ)-1) := by
  have he (i j : Fin n) : (star a).d i j =
      (if i = a then (1:ℝ) else 0) + (if j = a then 1 else 0) -
        (if i = a then (if j = a then 2 else 0) else 0) := by
    by_cases hi : i = a <;> by_cases hj : j = a <;> norm_num [star,spike,line,hi,hj]
  simp [mass, total, box, he, sum_add_distrib, sum_sub_distrib, nsmul_eq_mul]
  ring

theorem star_energy (a : Fin n) : energy (star a) = 2*((n:ℝ)-1) := by
  rw [← star_mass a]
  unfold energy dot mass
  congr 1
  funext i j
  rcases binary a i j with h | h <;> simp [h]

theorem star_dot (a b : Fin n) (hab : a ≠ b) : dot (star a) (star b) = 2 := by
  have he (i j : Fin n) : (star a).d i j * (star b).d i j =
      (if i = a then (if j = b then (1:ℝ) else 0) else 0) +
      (if i = b then (if j = a then 1 else 0) else 0) := by
    by_cases hi : i = a <;> by_cases hj : j = a <;>
      by_cases hu : i = b <;> by_cases hv : j = b <;>
      simp_all [star,spike,line, Ne.symm hab]
  simp [dot,total,box,he,sum_add_distrib]
  norm_num

theorem star_pos (hn : 2 ≤ n) (a : Fin n) : 0 < energy (star a) := by
  have h : (2:ℝ) ≤ n := by exact_mod_cast hn
  rw [star_energy]
  linarith

theorem spike_dist (a i j : Fin n) {t : ℝ} (ht : 0 ≤ t) :
    (spike a t).d i j = t * (star a).d i j := by
  by_cases hi : i = a <;> by_cases hj : j = a <;>
    simp [star,spike,line,hi,hj,abs_of_nonneg ht]

/-- Every nonnegative raw score is attained without collapsing either input. -/
theorem raw_attained (hn : 2 ≤ n) (a : Fin n) (t : ℝ) (ht : 0 ≤ t) :
    0 < energy (spike a (1+t)) ∧ raw (star a) (spike a (1+t)) = t := by
  have hp := star_pos hn a
  have h (i j : Fin n) := spike_dist a i j (show 0 ≤ 1+t by linarith)
  have he : energy (spike a (1+t)) = (1+t)^2 * energy (star a) := by
    rw [← off_energy, ← off_energy, ← off_mul]
    simp only [h, mul_pow]
  have hr : err (star a) (spike a (1+t)) 1 = t^2 * energy (star a) := by
    rw [err, ← off_energy, ← off_mul]
    congr 1
    funext i j
    rw [h]
    ring
  rw [he,raw,hr,mul_div_cancel_right₀ _ hp.ne',Real.sqrt_sq ht]
  exact ⟨by positivity, rfl⟩

theorem sn_attained (hn : 2 ≤ n) (a b : Fin n) (hab : a ≠ b) :
    sn (star a) (star b) = snMax n := by
  have h : (2:ℝ) ≤ n := by exact_mod_cast hn
  have hp : (0:ℝ) < n - 1 := by linarith
  rw [sn_eq _ _ (star_pos hn a) (star_pos hn b), star_dot a b hab, star_energy, star_energy,
      snMax]
  congr 2
  field_simp

end Stress
