import IVM.Singleton

noncomputable section
namespace IVM
open Finset

/-- Natural subtraction truncates at zero. -/
def forced (n k : ℕ) := 2*k - n
def lower (n k : ℕ) : ℝ := ((max 2 (forced n k) : ℕ) - (n : ℝ)) / n
def upper (n k : ℕ) : ℝ := ((n : ℝ) - forced n k) / n

namespace Data
variable {α : Type} (D : Data α)

theorem forced_le : forced D.N D.k ≤ D.singles.card := by
  have hh (c : ℕ) (_ : c ∈ D.C) :
      2 ≤ D.m c + (if D.m c = 1 then 1 else 0 : ℕ) := by
    have := D.hm c
    split <;> omega
  have h := sum_le_sum hh
  rw [sum_const, sum_add_distrib, sum_boole, show D.C.card = D.k from card_range _,
    smul_eq_mul, Nat.cast_id] at h
  unfold forced N singles
  omega

variable [PseudoMetricSpace α]

theorem single_bounds :
    (D.singles.card : ℝ) ≤ D.total ∧ D.total + D.singles.card ≤ 2 * D.N := by
  have h (c : ℕ) :
      (if D.m c = 1 then (1:ℝ) else 0) ≤ D.mass c ∧
      D.mass c + (if D.m c = 1 then (1:ℝ) else 0) ≤ 2 * D.m c := by
    split
    · rename_i he
      rw [D.single_mass he, he]
      norm_num
    · refine ⟨D.mass_nn c,?_⟩
      have hh := sum_le_sum (s := D.I c) (fun i _ => (D.cost_bounds c i).2)
      simpa [mass,I,mul_comm] using hh
  have hl := sum_le_sum (s := D.C) (fun c _ => (h c).1)
  have hu := sum_le_sum (s := D.C) (fun c _ => (h c).2)
  rw [sum_boole] at hl
  rw [sum_add_distrib,sum_boole,← mul_sum] at hu
  exact ⟨hl,by simpa only [N,Nat.cast_sum] using hu⟩

theorem score_eq : D.score = (D.total - D.N) / D.N := by
  rw [total_eq,add_sub_cancel_left,score]

/-- Sharp universal bounds for the sample mean of the row silhouettes. -/
theorem bounds : lower D.N D.k ≤ D.score ∧ D.score ≤ upper D.N D.k := by
  have hs : (forced D.N D.k : ℝ) ≤ D.singles.card := by exact_mod_cast D.forced_le
  obtain ⟨hl,hu⟩ := D.single_bounds
  have hm : (↑(max 2 (forced D.N D.k) : ℕ) : ℝ) ≤ D.total := by
    rw [Nat.cast_max, Nat.cast_ofNat]
    exact max_le D.basic_lower (hs.trans hl)
  rw [D.score_eq,lower,upper]
  exact ⟨div_le_div_of_nonneg_right (by linarith) (by positivity),
    div_le_div_of_nonneg_right (by linarith) (by positivity)⟩

end Data
end IVM
