import IVM.Score

noncomputable section
namespace IVM.Data
open Finset
variable {α : Type} [PseudoMetricSpace α] (D : Data α)

/-- Half the mean within-class distance, with self excluded in a. -/
def radius (c : ℕ) := (∑ i ∈ D.I c, D.a c i) / (2 * D.m c)

theorem radius_nn (c : ℕ) : 0 ≤ D.radius c :=
  div_nonneg (sum_nonneg fun _ _ => D.a_nn _ _) (by positivity)

theorem sum_a (c : ℕ) : ∑ i ∈ D.I c, D.a c i = 2 * D.m c * D.radius c := by
  have := D.mp c
  rw [radius,mul_div_cancel₀ _ (by positivity)]

theorem avg_sum (c : ℕ) (z : α) :
    ∑ i ∈ D.I c, dist z (D.x c i) = D.m c * D.avg c z := by
  rw [avg,mul_div_cancel₀ _ (D.mp c).ne']

theorem within_sum {c : ℕ} (hm : 1 < D.m c) (i : ℕ) :
    ∑ j ∈ D.I c, dist (D.x c i) (D.x c j) = D.a c i * ((D.m c : ℝ)-1) := by
  have ht : (1:ℝ) < D.m c := by exact_mod_cast hm
  rw [a,div_mul_cancel₀ _ (sub_pos.mpr ht).ne']

theorem a_le {c i : ℕ} (hm : 1 < D.m c) (hi : i ∈ D.I c) :
    D.a c i ≤ D.m c * D.radius c := by
  have ht : (1:ℝ) < D.m c := by exact_mod_cast hm
  have h : ∑ j ∈ (D.I c).erase i, dist (D.x c i) (D.x c j) ≤
      ∑ j ∈ (D.I c).erase i, D.a c j * ((D.m c : ℝ)-1) := by
    refine sum_le_sum fun j _ => ?_
    rw [← D.within_sum hm,dist_comm]
    exact single_le_sum (f := fun t => dist (D.x c j) (D.x c t)) (fun _ _ => dist_nonneg) hi
  rw [sum_erase_eq_sub hi,dist_self,sub_zero, D.within_sum hm, ← sum_mul, sum_erase_eq_sub hi, D.sum_a] at h
  have := le_of_mul_le_mul_right h (sub_pos.mpr ht)
  linarith

theorem radius_le {c : ℕ} (hm : 1 < D.m c) (z : α) :
    D.radius c ≤ D.avg c z := by
  have ht : (1:ℝ) < D.m c := by exact_mod_cast hm
  have hh (i : ℕ) (hi : i ∈ D.I c) :
      D.a c i * ((D.m c : ℝ)-1) ≤
      ((D.m c : ℝ)-1) * dist z (D.x c i) +
        ((∑ j ∈ D.I c, dist z (D.x c j)) - dist z (D.x c i)) := by
    have h := sum_le_sum (s := (D.I c).erase i)
      (fun j _ => dist_triangle (D.x c i) z (D.x c j))
    rw [sum_erase_eq_sub hi,dist_self,sub_zero, D.within_sum hm, sum_add_distrib, sum_const,
      card_erase_of_mem hi, nsmul_eq_mul, sum_erase_eq_sub hi, dist_comm (D.x c i) z] at h
    simpa [I,Nat.cast_sub (D.hm c)] using h
  have h := sum_le_sum hh
  rw [← sum_mul,D.sum_a,sum_add_distrib,← mul_sum,sum_sub_distrib,sum_const,nsmul_eq_mul,
    D.avg_sum] at h
  have hc : (D.I c).card = D.m c := card_range _
  rw [hc] at h
  apply le_of_mul_le_mul_left _ (show (0:ℝ) < 2 * D.m c * ((D.m c : ℝ)-1) by
    have := sub_pos.mpr ht
    positivity)
  linarith

theorem avg_triangle (c : ℕ) (z u : α) :
    dist z u ≤ D.avg c z + D.avg c u := by
  have h := sum_le_sum (s := D.I c) (fun j _ => dist_triangle z (D.x c j) u)
  simp_rw [fun j => dist_comm (D.x c j) u] at h
  rw [sum_const,nsmul_eq_mul,sum_add_distrib,D.avg_sum,D.avg_sum,← mul_add] at h
  rw [show (D.I c).card = D.m c from card_range _] at h
  exact le_of_mul_le_mul_left h (D.mp c)

theorem zero_radius {c : ℕ} (hm : 1 < D.m c) (hr : D.radius c = 0) :
    2 ≤ D.mass c := by
  have ht : (2:ℝ) ≤ D.m c := by exact_mod_cast hm
  have h (i : ℕ) (hi : i ∈ D.I c) : 1 ≤ D.cost c i := by
    have ha := D.a_le hm hi
    rw [hr,mul_zero] at ha
    rw [cost,s,if_neg hm.ne',le_antisymm ha (D.a_nn _ _),sub_zero,max_eq_right (D.b_nn _ _)]
    exact le_add_of_nonneg_right (div_nonneg (D.b_nn _ _) (D.b_nn _ _))
  exact le_trans (by simpa [I] using ht) (sum_le_sum h)

end IVM.Data
