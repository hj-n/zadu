import IVM.Scatter

noncomputable section
namespace IVM.Data
open Finset
variable {α : Type} [PseudoMetricSpace α] (D : Data α)
variable {c i : ℕ} {R t : ℝ}

theorem mass_le_total {c : ℕ} (hc : c ∈ D.C) : D.mass c ≤ D.total :=
  single_le_sum (f := D.mass) (fun _ _ => D.mass_nn _) hc

theorem two_le_total {c d : ℕ} (hc : c ∈ D.C) (hd : d ∈ D.C.erase c) :
    D.mass c + D.mass d ≤ D.total := by
  have h := single_le_sum (f := D.mass) (fun _ _ => D.mass_nn _) hd
  rw [sum_erase_eq_sub hc] at h
  unfold total
  linarith

theorem positive_radius (h : D.total < 2) (hc : c ∈ D.C) (hm : 1 < D.m c) :
    0 < D.radius c := by
  refine (D.radius_nn c).lt_of_ne fun he => ?_
  exact h.not_ge ((D.zero_radius hm he.symm).trans (D.mass_le_total hc))

/-- A common affine lower support for the shifted silhouette at b ≥ t.
Multiplication by a in the negative-score branch leaves t(a − 2R)². -/
theorem support (hR : 0 < R) (ht : 0 ≤ t) (htr : t ≤ R) (hb : t ≤ D.b c i) :
    t * (4*R - D.a c i) ≤ 4*R^2 * D.cost c i := by
  by_cases h : D.cost c i < 1
  · have ha : 0 < D.a c i := by
      by_contra! h'
      have hz := D.b_nn c i
      have hh := D.a_nn c i
      unfold cost s at h
      split at h
      · linarith
      · have : 0 ≤ (D.b c i - D.a c i) / max (D.a c i) (D.b c i) :=
          div_nonneg (by linarith) (hh.trans (le_max_left _ _))
        linarith
    rw [D.low_cost h] at hb
    apply le_of_mul_le_mul_right _ ha
    linarith [mul_le_mul_of_nonneg_left hb (sq_nonneg R),
      mul_nonneg ht (sq_nonneg (D.a c i - 2*R))]
  · have hh := le_of_not_gt h
    linarith [mul_le_mul_of_nonneg_left hh (sq_nonneg R),
      mul_nonneg ht (D.a_nn c i),mul_le_mul_of_nonneg_right htr hR.le]

theorem class_support (hm : 1 < D.m c) (hR : 0 < R) (ht : 0 ≤ t)
    (htr : t ≤ R) (hr : D.radius c ≤ R) (hb : ∀ i ∈ D.I c, t ≤ D.b c i) :
    t * (8*R - 4*D.radius c) ≤ 4*R^2 * D.mass c := by
  have ha := sum_le_sum (fun i hi => D.support hR ht htr (hb i hi))
  rw [← mul_sum, sum_sub_distrib,sum_const,nsmul_eq_mul,D.sum_a,← mul_sum,
    show (D.I c).card = D.m c from card_range _] at ha
  have hn : (2:ℝ) ≤ D.m c := by exact_mod_cast hm
  have hh : 0 ≤ 4*R - 2*D.radius c := by linarith
  unfold mass
  linarith [mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hn hh) ht]

/-- With no singletons use the two smallest half mean within-class distances. -/
theorem ordinary (hm : ∀ c ∈ D.C, 1 < D.m c) : 2 ≤ D.total := by
  by_contra! h
  have hc : D.C.Nonempty := ⟨0,mem_range.mpr (by have := D.hk; omega)⟩
  obtain ⟨c,hc,hmin⟩ := D.C.exists_min_image D.radius hc
  obtain ⟨d,hd,hnext⟩ := (D.C.erase c).exists_min_image D.radius (D.other c)
  have hd' := (mem_erase.mp hd).2
  have hr := D.positive_radius h hd' (hm _ hd')
  have hcd := hmin d hd'
  have ha := D.class_support (hm c hc) hr hr.le le_rfl hcd (by
    intro i _
    obtain ⟨j,hj,e⟩ := D.rival c i
    rw [e]
    exact (hnext _ hj).trans (D.radius_le (hm j (mem_erase.mp hj).2) _))
  have hb := D.class_support (hm d hd') hr (D.radius_nn c) hcd le_rfl (by
    intro i _
    obtain ⟨j,hj,e⟩ := D.rival d i
    rw [e]
    have hj' := (mem_erase.mp hj).2
    exact (hmin _ hj').trans (D.radius_le (hm j hj') _))
  have hu := (D.two_le_total hc hd).trans_lt h
  linarith [mul_lt_mul_of_pos_left hu (show 0 < D.radius d ^ 2 by positivity)]

end IVM.Data
