import IVM.Ordinary

noncomputable section
namespace IVM.Data
open Finset
variable {α : Type} [PseudoMetricSpace α] (D : Data α)

def ratio (z : α) (c : ℕ) := D.avg c z / D.radius c

/-- If the budget is less than two, a singleton consumes one. Every
remaining class has positive radius and each remaining score is negative. -/
theorem one_single {s : ℕ} (hs : s ∈ D.C) (hms : D.m s = 1) : 2 ≤ D.total := by
  by_contra! h
  let E := D.C.erase s
  let z := D.x s 0
  let Q := ∑ c ∈ E, D.ratio z c
  have ht : ∑ c ∈ E, D.mass c < 1 := by
    unfold E
    rw [sum_erase_eq_sub hs, D.single_mass hms]
    unfold total at h
    linarith
  have hmass (c) (hc : c ∈ E) : D.mass c < 1 :=
    (single_le_sum (f := D.mass) (fun _ _ => D.mass_nn _) hc).trans_lt ht
  have hm (c) (hc : c ∈ E) : 1 < D.m c := by
    have := D.hm c
    have hn : D.m c ≠ 1 := fun e => (hmass c hc).ne (D.single_mass e)
    omega
  have hr (c) (hc : c ∈ E) := D.positive_radius h (mem_erase.mp hc).2 (hm c hc)
  have hq (c) (hc : c ∈ E) : 1 ≤ D.ratio z c := by
    rw [ratio,le_div_iff₀ (hr c hc),one_mul]
    exact D.radius_le (hm c hc) _
  have hn (c) (hc : c ∈ E) : 0 ≤ D.ratio z c := zero_le_one.trans (hq c hc)
  have hQ : 1 ≤ Q := by
    obtain ⟨c,hc⟩ := D.other s
    exact (hq c hc).trans (single_le_sum hn hc)
  have hQ' : 0 < Q := zero_lt_one.trans_le hQ
  have hb (c) (hc : c ∈ E) (i : ℕ) : dist z (D.x c i) ≤ Q * D.b c i := by
    obtain ⟨j,hj,e⟩ := D.rival c i
    by_cases hj' : j = s
    · subst j
      have hv : D.b c i = dist z (D.x c i) := by
        simpa [avg,I,hms,z,dist_comm] using e
      rw [← hv]
      exact le_mul_of_one_le_left (D.b_nn c i) hQ
    have hjE : j ∈ E := mem_erase.mpr ⟨hj',(mem_erase.mp hj).2⟩
    have hsum : 1 + D.ratio z j ≤ Q := by
      have hij : j ∈ E.erase c := mem_erase.mpr ⟨(mem_erase.mp hj).1,hjE⟩
      have hu := single_le_sum (f := D.ratio z)
        (fun i hi => hn i (mem_erase.mp hi).2) hij
      rw [sum_erase_eq_sub hc] at hu
      unfold Q
      linarith [hq c hc]
    have hrj : D.radius j ≤ D.b c i := e.symm ▸ D.radius_le (hm j hjE) _
    have hjz : D.avg j z = D.ratio z j * D.radius j := by
      rw [ratio,div_mul_cancel₀ _ (hr j hjE).ne']
    have hv := D.avg_triangle j z (D.x c i)
    rw [← e,hjz] at hv
    linarith [mul_le_mul_of_nonneg_right hsum (D.b_nn c i),
      mul_le_mul_of_nonneg_left hrj (hn j hjE)]
  have hsummand (c) (hc : c ∈ E) : D.ratio z c ≤ Q * D.mass c := by
    have hi (i) (hi : i ∈ D.I c) :
        dist z (D.x c i) ≤ Q * D.cost c i * (D.m c * D.radius c) := by
      have hl := (single_le_sum (f := D.cost c)
        (fun j _ => (D.cost_bounds c j).1) hi).trans_lt (hmass c hc)
      have hd := hb c hc i
      rw [D.low_cost hl, ← mul_assoc] at hd
      exact hd.trans (mul_le_mul_of_nonneg_left (D.a_le (hm c hc) hi)
        (mul_nonneg hQ'.le (D.cost_bounds c i).1))
    have hu := sum_le_sum hi
    rw [D.avg_sum,← sum_mul,← mul_sum] at hu
    rw [ratio,div_le_iff₀ (hr c hc)]
    apply le_of_mul_le_mul_left _ (D.mp c)
    unfold mass
    linarith
  have hh := sum_le_sum hsummand
  rw [← mul_sum] at hh
  exact (not_lt_of_ge hh) (show Q * (∑ c ∈ E, D.mass c) < Q from
    mul_lt_of_lt_one_right hQ' ht)

theorem basic_lower : 2 ≤ D.total := by
  by_cases h : ∃ c ∈ D.C, D.m c = 1
  · obtain ⟨c,hc,hm⟩ := h
    exact D.one_single hc hm
  · push Not at h
    exact D.ordinary fun c hc => by have := D.hm c; have := h c hc; omega

end IVM.Data
