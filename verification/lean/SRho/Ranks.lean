import SRho.Geometry

noncomputable section
namespace SRho
open Finset

/-- Twice the centered midrank gives one vote for each shorter distance,
minus one for each longer distance, and zero on ties. -/
def vote (a b : ℤ) : ℝ := (if b < a then 1 else 0) - (if a < b then 1 else 0)
def rank (g : ℕ) (p : Slot → ℤ) (e : Edge) : ℝ :=
  ∑ d ∈ edges g, vote (dist p e) (dist p d)

def midrank (g : ℕ) (p : Slot → ℤ) (e : Edge) : ℝ :=
  (1 + ((edges g).filter fun d => dist p d < dist p e).card +
    (((edges g).filter fun d => dist p d ≤ dist p e).card : ℝ)) / 2

theorem centered (g : ℕ) (p : Slot → ℤ) (e : Edge) :
    rank g p e = 2 * (midrank g p e - ((edges g).card + 1 : ℝ) / 2) := by
  have hv (a b : ℤ) : vote a b = (if b < a then (1:ℝ) else 0) +
      (if b ≤ a then (1:ℝ) else 0) - 1 := by
    unfold vote
    split_ifs <;> first | omega | norm_num
  unfold rank midrank
  simp_rw [hv]
  rw [sum_sub_distrib,sum_add_distrib,sum_boole,sum_boole,sum_const,nsmul_eq_mul]
  ring

theorem sum_rank (g : ℕ) (p : Slot → ℤ) : ∑ e ∈ edges g, rank g p e = 0 := by
  unfold rank vote
  simp_rw [sum_sub_distrib]
  rw [sum_comm]
  exact sub_self _

def energy (g : ℕ) (p : Slot → ℤ) := ∑ e ∈ edges g, (rank g p e)^2
def error (g : ℕ) := ∑ e ∈ edges g, (rank g x e - rank g y e)^2
def rho (g : ℕ) := (∑ e ∈ edges g, rank g x e * rank g y e) /
  (Real.sqrt (energy g x) * Real.sqrt (energy g y))

variable {g : ℕ} {e : Edge}

theorem rank_perm (he : e ∈ edges g) : rank g y e = rank g x (perm e) := by
  apply sum_bij' (fun d _ => perm d) (fun d _ => perm d)
    (fun _ h => (perm_ok h).1) (fun _ h => (perm_ok h).1)
    (fun _ h => (perm_ok h).2.1) (fun _ h => (perm_ok h).2.1)
  intro d hd
  rw [(perm_ok he).2.2,(perm_ok hd).2.2]

theorem same_energy (g : ℕ) : energy g y = energy g x := by
  apply sum_bij' (fun d _ => perm d) (fun d _ => perm d)
    (fun _ h => (perm_ok h).1) (fun _ h => (perm_ok h).1)
    (fun _ h => (perm_ok h).2.1) (fun _ h => (perm_ok h).2.1)
  intro e he
  rw [rank_perm he]

theorem rho_identity (hp : 0 < energy g x) :
    rho g = 1 - error g / (2 * energy g x) := by
  have hs : error g = energy g x + energy g y -
      2 * ∑ e ∈ edges g, rank g x e * rank g y e := by
    unfold error energy
    rw [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [rho,hs,same_energy,Real.mul_self_sqrt hp.le]
  field_simp
  ring

private theorem mono_vote {a b d : ℤ} (h : a < b) : vote a d ≤ vote b d := by
  unfold vote
  split_ifs <;> first | omega | norm_num

theorem error_pos (hg : 0 < g) : 0 < error g := by
  let e : Edge := ((0,0),0,1)
  have he : e ∈ edges g := mem_edges.mpr ⟨hg,hg,Or.inr ⟨rfl,by decide⟩⟩
  have h : dist x e < dist x (perm e) := by decide +kernel
  have hr : rank g x e < rank g x (perm e) := by
    apply sum_lt_sum (fun _ _ => mono_vote h)
    exact ⟨e,he,by simp [vote,h,h.not_gt]⟩
  rw [← rank_perm he] at hr
  exact sum_pos' (fun _ _ => sq_nonneg _) ⟨e,he,sq_pos_of_ne_zero (sub_ne_zero.mpr hr.ne)⟩

theorem band_card (g k : ℕ) :
    ((edges g).filter fun e => gap e = k).card ≤ g * 9 := by
  let t := range g ×ˢ (univ : Finset (Slot × Slot))
  have hc : t.card = g * 9 := by simp [t,Fintype.card_prod]
  rw [← hc]
  apply card_le_card_of_injOn (fun e => (e.1.1,e.2))
  · rintro ⟨⟨i,j⟩,a,b⟩ he
    exact mem_product.mpr ⟨mem_range.mpr (mem_edges.mp (mem_filter.mp he).1).1,mem_univ _⟩
  · rintro ⟨⟨i,j⟩,a,b⟩ he ⟨⟨r,s⟩,c,d⟩ hd hh
    simp only [mem_coe, mem_filter,mem_edges,gap,Prod.mk.injEq] at *
    obtain ⟨rfl,rfl,rfl⟩ := hh
    have : j = s := by omega
    simp [this]

theorem rank_shift (he : e ∈ edges g) :
    |rank g x e - rank g y e| ≤ 18 * (g : ℝ) := by
  let s := (edges g).filter fun d => gap d = gap e
  let f := fun d => vote (dist x e) (dist x d) - vote (dist y e) (dist y d)
  have hb : ∑ d ∈ s, f d = ∑ d ∈ edges g, f d := by
    apply sum_subset (filter_subset _ _)
    intro d hd hn
    have h : gap d ≠ gap e := fun h => hn (mem_filter.mpr ⟨hd,h⟩)
    rcases h.lt_or_gt with h|h
    · have a := gap_order local_maps.1 hd he h
      have b := gap_order local_maps.2.1 hd he h
      simp [f,vote,a,b,a.not_gt,b.not_gt]
    · have a := gap_order local_maps.1 he hd h
      have b := gap_order local_maps.2.1 he hd h
      simp [f,vote,a,b,a.not_gt,b.not_gt]
  unfold rank
  rw [← sum_sub_distrib, ← hb]
  apply (abs_sum_le_sum_abs f s).trans
  have hc : (s.card : ℝ) ≤ (g : ℝ) * 9 := by exact_mod_cast band_card g (gap e)
  apply (sum_le_sum (g := fun _ => (2 : ℝ)) ?_).trans
  · rw [sum_const,nsmul_eq_mul]
    linarith
  · intro d _
    unfold f vote
    split_ifs <;> norm_num

theorem error_upper (g : ℕ) : error g ≤ 2916 * (g : ℝ)^4 := by
  have hc : (edges g).card ≤ g * g * 9 := by
    apply (card_le_card (filter_subset _ _)).trans
    rw [box_card,card_range]
  have hc' : ((edges g).card : ℝ) ≤ (g : ℝ) * g * 9 := by exact_mod_cast hc
  apply (sum_le_sum (g := fun _ => (18 * (g : ℝ))^2) ?_).trans
  · rw [sum_const,nsmul_eq_mul]
    nlinarith [mul_le_mul_of_nonneg_right hc' (sq_nonneg (18 * (g : ℝ)))]
  · intro e he
    rw [sq_le_sq]
    exact (rank_shift he).trans (le_abs_self _)

/-- The arithmetic mean of the average ranks, including tied blocks. -/
theorem mean_midrank (hg : 0 < g) (p : Slot → ℤ) :
    (∑ e ∈ edges g, midrank g p e) / (edges g).card = ((edges g).card + 1 : ℝ) / 2 := by
  have hc : 0 < (edges g).card :=
    card_pos.mpr ⟨((0,0),0,1),mem_edges.mpr ⟨hg,hg,Or.inr ⟨rfl,by decide⟩⟩⟩
  have h := sum_rank g p
  simp_rw [centered] at h
  rw [← mul_sum, sum_sub_distrib,sum_const,nsmul_eq_mul] at h
  rw [div_eq_iff (by positivity)]
  linarith

def deviation (g : ℕ) (p : Slot → ℤ) (e : Edge) : ℝ :=
  midrank g p e - (∑ d ∈ edges g, midrank g p d) / (edges g).card

theorem pearson_midrank (hg : 0 < g) :
    rho g = (∑ e ∈ edges g, deviation g x e * deviation g y e) /
      (Real.sqrt (∑ e ∈ edges g, (deviation g x e)^2) *
       Real.sqrt (∑ e ∈ edges g, (deviation g y e)^2)) := by
  have hr (p : Slot → ℤ) (e : Edge) : rank g p e = 2 * deviation g p e := by
    rw [centered,deviation,mean_midrank hg]
  have hs (p : Slot → ℤ) : Real.sqrt (energy g p) =
      2 * Real.sqrt (∑ e ∈ edges g, (deviation g p e)^2) := by
    unfold energy
    simp_rw [hr, mul_pow]
    rw [← mul_sum,Real.sqrt_mul (by norm_num),Real.sqrt_sq (by norm_num)]
  have he (e : Edge) : rank g x e * rank g y e =
      4 * (deviation g x e * deviation g y e) := by rw [hr,hr]; ring
  rw [rho,hs,hs]
  simp_rw [he]
  rw [← mul_sum,show ∀ a b : ℝ, 2*a*(2*b)=4*(a*b) from fun a b => by ring,
    mul_div_mul_left _ _ (by norm_num : (4:ℝ) ≠ 0)]

end SRho
