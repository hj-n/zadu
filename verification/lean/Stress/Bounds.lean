import Stress.Moments

noncomputable section
namespace Stress
open Finset
variable {n : ℕ}

def err (x y : Space n) (a : ℝ) :=
  off fun i j => (x.d i j - a * y.d i j)^2
def raw (x y : Space n) := Real.sqrt (err x y 1 / energy x)
def sn (x y : Space n) := Real.sqrt (err x y (dot x y / energy y) / energy x)

def isoErr (x y : Space n) (f : ℝ → ℝ) :=
  off fun i j => (y.d i j - f (x.d i j))^2
def errors (x y : Space n) := {e : ℝ | ∃ f : ℝ → ℝ, Monotone f ∧ isoErr x y f = e}
def nm (x y : Space n) := Real.sqrt (sInf (errors x y) / energy y)

def snMax (n : ℕ) := Real.sqrt (1 - 1 / ((n:ℝ)-1)^2)
def nmMax (n : ℕ) := Real.sqrt (1 - 2 / (n:ℝ))

theorem off_sq_nn (g : Matrix n) : 0 ≤ off (fun i j => g i j ^ 2) := by
  unfold off total box
  exact sum_nonneg fun i _ => sum_nonneg fun j _ => by dsimp only; split <;> positivity

theorem err_eq (x y : Space n) (a : ℝ) :
    err x y a = energy x - 2*a*dot x y + a^2*energy y := by
  have he (i j : Fin n) : (x.d i j - a * y.d i j)^2 =
      x.d i j ^ 2 + (-2*a) * (x.d i j * y.d i j) + a^2 * y.d i j ^ 2 := by ring
  simp only [err, he, off_add, off_mul, off_dot, off_energy]
  ring

theorem sn_eq (x y : Space n) (hx : 0 < energy x) (hy : 0 < energy y) :
    sn x y = Real.sqrt (1 - dot x y ^ 2 / (energy x * energy y)) := by
  rw [sn,err_eq]
  congr 1
  field_simp
  ring

theorem sn_bound (hn : 2 ≤ n) (x y : Space n) (hx : 0 < energy x) (hy : 0 < energy y) :
    0 ≤ sn x y ∧ sn x y ≤ snMax n := by
  have h2 : (2:ℝ) ≤ n := by exact_mod_cast hn
  have h1 : (0:ℝ) < n - 1 := by linarith
  rw [sn_eq x y hx hy]
  refine ⟨Real.sqrt_nonneg _, Real.sqrt_le_sqrt (sub_le_sub_left ?_ _)⟩
  apply (div_le_div_iff₀ (sq_pos_of_pos h1) (mul_pos hx hy)).mpr
  simpa only [one_mul, mul_comm (dot x y ^ 2)] using angle hn x y hx hy

theorem iso_nn (x y : Space n) : BddBelow (errors x y) := by
  refine ⟨0, ?_⟩
  rintro _ ⟨f,_,rfl⟩
  exact off_sq_nn (fun i j => y.d i j - f (x.d i j))

theorem iso_const (x y : Space n) (c : ℝ) :
    isoErr x y (fun _ => c) = energy y - 2*c*mass y + (n:ℝ)*(n-1 : ℝ)*c^2 := by
  have he (i j : Fin n) : (y.d i j - c)^2 =
      y.d i j ^ 2 + (-2*c) * y.d i j + c^2 := by ring
  simp only [isoErr, he, off_add, off_mul, off_const, off_mass, off_energy]
  ring

theorem nm_bound (hn : 2 ≤ n) (x y : Space n) (hy : 0 < energy y) :
    0 ≤ nm x y ∧ nm x y ≤ nmMax n := by
  have h2 : (2:ℝ) ≤ n := by exact_mod_cast hn
  have h1 : (0:ℝ) < n - 1 := by linarith
  have hp : (0:ℝ) < n := by linarith
  let c := mass y / ((n:ℝ)*(n-1:ℝ))
  have hle : sInf (errors x y) ≤ isoErr x y (fun _ => c) :=
    csInf_le (iso_nn x y) ⟨_,monotone_const,rfl⟩
  rw [iso_const] at hle
  refine ⟨Real.sqrt_nonneg _, Real.sqrt_le_sqrt ((div_le_iff₀ hy).mpr (hle.trans ?_))⟩
  unfold c
  field_simp
  nlinarith only [moments y]

theorem strict (hn : 2 ≤ n) : snMax n < 1 ∧ nmMax n < 1 := by
  have h2 : (2:ℝ) ≤ n := by exact_mod_cast hn
  have h1 : (0:ℝ) < n - 1 := by linarith
  have hp : (0:ℝ) < n := by linarith
  unfold snMax nmMax
  constructor <;> rw [Real.sqrt_lt' one_pos] <;> rw [one_pow] <;>
    exact sub_lt_self _ (by positivity)

theorem identity (x : Space n) (hx : 0 < energy x) :
    raw x x = 0 ∧ sn x x = 0 ∧ nm x x = 0 := by
  have he : err x x 1 = 0 := by simp [err, off, total, box]
  have hi : IsLeast (errors x x) 0 := by
    refine ⟨⟨id, monotone_id, ?_⟩, ?_⟩
    · simp [isoErr,off,total,box]
    · rintro _ ⟨f,_,rfl⟩
      exact off_sq_nn (fun i j => x.d i j - f (x.d i j))
  have h : dot x x / energy x = 1 := div_self hx.ne'
  simp [raw,sn,nm,h,he,hi.csInf_eq]

end Stress
