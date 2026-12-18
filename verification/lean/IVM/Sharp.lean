import IVM.Construction

noncomputable section
namespace IVM
open Finset
variable {n k t c : ℕ} {hk : 2 ≤ k}

theorem mixed_mass (ht : 1 ≤ t) (htk : t < k) (hc : t ≤ c) (hck : c < k)
    (htwo : 2 < k → 2 ≤ t) (n : ℕ) :
    (layout n k t hk (overlap t)).mass c = if k = 2 then 1 else 0 := by
  let D := layout n k t hk (overlap t)
  have hm : 1 < D.m c := size_ge hc
  have hp : (0 : ℝ) < (D.m c : ℝ)-1 := sub_pos.mpr (by exact_mod_cast hm)
  have hx (i : ℕ) : D.x c i = if i = 0 then 1 else 0 := by
    simp [D,layout,overlap,hc.not_gt]
  have hs (j : ℕ) (hj : j < t) (z : ℝ) : D.avg j z = dist z (j:ℝ) := by
    have hu (i : ℕ) : D.x j i = (j:ℝ) := by simp [D,layout,overlap,hj]
    rw [constant_avg (fun i => (hu i).trans (hu 0).symm), hu]
  have hm0 : 0 ∈ D.I c := mem_range.mpr (by omega)
  have hr (j : ℕ) (hj : j < t) : j ∈ D.C.erase c :=
    mem_erase.mpr ⟨by omega, mem_range.mpr (show j < k by omega)⟩
  have h0 : D.cost c 0 = if k = 2 then 1 else 0 := by
    have ha : D.a c 0 = 1 := by
      have hu : ∑ j ∈ (D.I c).erase 0, dist (D.x c 0) (D.x c j) =
          ∑ _j ∈ (D.I c).erase 0, (1:ℝ) := by
        exact sum_congr rfl fun j hj => by simp [hx,(mem_erase.mp hj).1,Real.dist_eq]
      rw [sum_erase_eq_sub hm0,dist_self,sub_zero,D.within_sum hm,sum_const,nsmul_eq_mul,
        card_erase_of_mem hm0, show (D.I c).card = D.m c from card_range _,
        Nat.cast_sub (D.hm c), Nat.cast_one, mul_one] at hu
      exact (mul_right_cancel₀ hp.ne' (hu.trans (one_mul _).symm))
    rw [Data.cost,Data.s,if_neg hm.ne',ha]
    by_cases h : k = 2
    · obtain ⟨j,hj,hb⟩ := D.rival c 0
      have hj' : j < k := mem_range.mp (mem_erase.mp hj).2
      have hjc := (mem_erase.mp hj).1
      have he : j = 0 := by omega
      subst j
      rw [hb, hs 0 ht, hx]
      norm_num [h,Real.dist_eq]
    · have h1 : 1 < t := htwo (by omega)
      have hb := D.b_le (hr 1 h1) 0
      rw [hs 1 h1,hx] at hb
      norm_num at hb
      rw [le_antisymm hb (D.b_nn _ _)]
      norm_num [h]
  have hz (i : ℕ) (_hi : i ∈ D.I c) (hne : i ≠ 0) : D.cost c i = 0 := by
    have hb := D.b_le (hr 0 ht) i
    rw [hs 0 ht,hx,if_neg hne] at hb
    norm_num at hb
    have ha : 0 < D.a c i := by
      apply div_pos _ hp
      exact sum_pos' (fun _ _ => dist_nonneg) ⟨0,hm0,by simp [hx,hne,Real.dist_eq]⟩
    rw [Data.cost,Data.s,if_neg hm.ne',le_antisymm hb (D.b_nn _ _),max_eq_left ha.le,
      zero_sub,neg_div,div_self ha.ne']
    norm_num
  change D.mass c = _
  rw [Data.mass,sum_eq_single_of_mem 0 hm0 hz,h0]

theorem lower_attained (hk : 2 ≤ k) (hn : k < n) :
    ∃ D : Data ℝ, D.N = n ∧ D.k = k ∧ D.score = lower n k := by
  let t := if k = 2 then 1 else max 2 (forced n k)
  have ht : 1 ≤ t := by unfold t; split <;> omega
  have htk : t < k := by unfold t forced; split <;> omega
  have htwo : 2 < k → 2 ≤ t := by unfold t; split <;> omega
  let D := layout n k t hk (overlap t)
  have hN : D.N = n := size_sum htk (by unfold t forced; split <;> omega) _
  have he (c : ℕ) (hc : c ∈ range k) : D.mass c =
      if c < t then 1 else if k = 2 then 1 else 0 := by
    split
    · rename_i h
      exact D.single_mass (size_one h)
    · rename_i h
      exact mixed_mass ht htk (le_of_not_gt h) (mem_range.mp hc) htwo n
  have hu : D.total = (↑(max 2 (forced n k) : ℕ) : ℝ) := by
    change ∑ c ∈ range k, D.mass c = _
    rw [sum_congr rfl he]
    by_cases h : k = 2
    · have hf : forced n k ≤ 2 := by unfold forced; omega
      rw [max_eq_left hf]
      simp [h]
    · simp only [if_neg h]
      rw [sum_boole, initial htk, card_range]
      simp [t,h]
  refine ⟨D,hN,rfl,?_⟩
  rw [D.score_eq,hu,hN,lower]

/-- Every sample is bounded, and both endpoints are attained on the real line. -/
theorem sharp (n k : ℕ) (hk : 2 ≤ k) (hn : k < n) :
    (∀ {α : Type} [PseudoMetricSpace α] (D : Data α), D.N = n → D.k = k →
      lower n k ≤ D.score ∧ D.score ≤ upper n k) ∧
    (∃ D : Data ℝ, D.N = n ∧ D.k = k ∧ D.score = lower n k) ∧
    (∃ D : Data ℝ, D.N = n ∧ D.k = k ∧ D.score = upper n k) := by
  refine ⟨?_,lower_attained hk hn,upper_attained hk hn⟩
  intro α _ D hN hK
  rw [← hN,← hK]
  exact D.bounds

end IVM
