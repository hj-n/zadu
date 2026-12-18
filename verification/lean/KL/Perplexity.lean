import KL.Density
import Mathlib.Tactic.FunProp

/-! SNE and t-SNE input rows. The diagonal is removed before fitting.
Use beta = 1/(2 sigma^2) and subtract the smallest squared distance. -/
noncomputable section
namespace KL
open Finset Real Filter Topology
variable {ι : Type} [Fintype ι] [Nonempty ι]

def Z (d : ι → ℝ) (b : ℝ) := ∑ i, exp (-(b * d i))
def soft (d : ι → ℝ) (b : ℝ) (i : ι) := exp (-(b * d i)) / Z d b
def entropy (p : ι → ℝ) := -∑ i, p i * log (p i)
def perp (d : ι → ℝ) (b : ℝ) := exp (entropy (soft d b))
def ties (d : ι → ℝ) := (univ.filter fun i => d i = 0).card
def nearest (d : ι → ℝ) (i : ι) : ℝ := (if d i = 0 then 1 else 0) / ties d

structure Centered (d : ι → ℝ) : Prop where
  nn : ∀ i, 0 ≤ d i
  zero : ∃ i, d i = 0

variable {d : ι → ℝ} {b c k : ℝ}

theorem zpos (d : ι → ℝ) (b : ℝ) : 0 < Z d b :=
  sum_pos (fun _ _ => exp_pos _) univ_nonempty

theorem soft_prob (d : ι → ℝ) (b : ℝ) : Prob (soft d b) := by
  refine ⟨fun i => div_pos (exp_pos _) (zpos d b), ?_⟩
  simp only [soft, div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ (zpos d b).ne'

omit [Nonempty ι] in
theorem soft_shift (d : ι → ℝ) (b a : ℝ) :
    soft (fun i => d i - a) b = soft d b := by
  have he (i : ι) : exp (-(b * (d i - a))) = exp (-(b * d i)) * exp (b*a) := by
    rw [← exp_add]; congr 1; ring
  funext i
  simp only [soft, Z, he, ← sum_mul]
  exact mul_div_mul_right _ _ (exp_pos _).ne'

private theorem entropy_identity (d : ι → ℝ) (b c : ℝ) :
    c * divg (soft d c) (soft d b) + b * divg (soft d b) (soft d c) =
    (c-b) * (entropy (soft d b) - entropy (soft d c)) := by
  let p := soft d b
  let q := soft d c
  let w := c * log (Z d b) - b * log (Z d c)
  have he (i : ι) : c * (q i * (log (q i) - log (p i))) +
      b * (p i * (log (p i) - log (q i))) =
      (c-b) * (q i * log (q i) - p i * log (p i)) + (q i - p i) * w := by
    have lp : log (p i) = -(b * d i) - log (Z d b) := by
      unfold p soft
      rw [log_div (exp_pos _).ne' (zpos d b).ne', log_exp]
    have lq : log (q i) = -(c * d i) - log (Z d c) := by
      unfold q soft
      rw [log_div (exp_pos _).ne' (zpos d c).ne', log_exp]
    rw [lp, lq]
    unfold w
    ring
  have h := sum_congr (s₁ := univ) rfl (fun i _ => he i)
  simp only [sum_add_distrib, ← mul_sum, ← sum_mul, sum_sub_distrib] at h
  have hp : ∑ i, p i = 1 := (soft_prob d b).total
  have hq : ∑ i, q i = 1 := (soft_prob d c).total
  rw [hp, hq, sub_self, zero_mul, add_zero] at h
  unfold divg entropy
  dsimp only [p, q] at h
  rw [h]
  ring

theorem perp_antitone (d : ι → ℝ) : AntitoneOn (perp d) (Set.Ici 0) := by
  intro b hb c hc h
  rcases h.eq_or_lt with rfl|hlt
  · exact le_rfl
  rw [perp, perp, exp_le_exp]
  have hpos := add_nonneg
    (mul_nonneg hc (nonneg (soft_prob d c) (soft_prob d b)))
    (mul_nonneg hb (nonneg (soft_prob d b) (soft_prob d c)))
  rw [entropy_identity] at hpos
  exact sub_nonneg.mp (nonneg_of_mul_nonneg_right hpos (sub_pos.mpr hlt))

theorem perp_strict (hd : Centered d) (hne : ∃ i, 0 < d i) :
    StrictAntiOn (perp d) (Set.Ici 0) := by
  intro b hb c _ h
  obtain ⟨i,hi⟩ := hne
  obtain ⟨j,hj⟩ := hd.zero
  have hz : Z d c < Z d b := by
    apply sum_lt_sum
    · exact fun a _ => exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right h.le (hd.nn a)))
    · exact ⟨i, mem_univ _, exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_right h hi))⟩
  have ne : soft d c ≠ soft d b := by
    intro he
    have hh := congrFun he j
    simp only [soft, hj, mul_zero, neg_zero, exp_zero, one_div, inv_inj] at hh
    exact hz.ne hh
  have hpos := add_pos_of_pos_of_nonneg
    (mul_pos (lt_of_le_of_lt hb h) (pos_of_ne (soft_prob d c) (soft_prob d b) ne))
    (mul_nonneg hb (nonneg (soft_prob d b) (soft_prob d c)))
  rw [entropy_identity] at hpos
  exact exp_lt_exp.mpr (sub_pos.mp (pos_of_mul_pos_right hpos (sub_pos.mpr h).le))

theorem perp_continuous (d : ι → ℝ) : Continuous (perp d) := by
  have hc : Continuous (Z d) := by unfold Z; fun_prop
  unfold perp entropy
  apply Continuous.rexp
  apply Continuous.neg
  apply continuous_finset_sum
  intro i _
  exact continuous_mul_log.comp ((show Continuous (fun b => exp (-(b*d i))) by fun_prop).div
    hc (fun b => (zpos d b).ne'))

theorem at_zero (d : ι → ℝ) : perp d 0 = Fintype.card ι := by
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  simp [perp, entropy, soft, Z, log_inv, exp_log hn]

omit [Nonempty ι] in
theorem ties_pos (hd : Centered d) : 0 < (ties d : ℝ) := by
  obtain ⟨i,hi⟩ := hd.zero
  have h : 0 < ties d := card_pos.mpr ⟨i, mem_filter.mpr ⟨mem_univ _,hi⟩⟩
  exact_mod_cast h

omit [Nonempty ι] in
theorem soft_limit (hd : Centered d) (i : ι) :
    Tendsto (fun b => soft d b i) atTop (𝓝 (nearest d i)) := by
  have he (j : ι) : Tendsto (fun b : ℝ => exp (-(b * d j))) atTop
      (𝓝 (if d j = 0 then 1 else 0)) := by
    by_cases h : d j = 0
    · simp [h]
    · rw [if_neg h]
      exact tendsto_exp_neg_atTop_nhds_zero.comp
        (tendsto_id.atTop_mul_const ((hd.nn j).lt_of_ne (Ne.symm h)))
  have hz : Tendsto (Z d) atTop (𝓝 (ties d : ℝ)) := by
    simpa only [Z, ties, sum_boole] using tendsto_finset_sum univ (fun j _ => he j)
  exact (he i).div hz (ties_pos hd).ne'

omit [Nonempty ι] in
theorem perp_limit (hd : Centered d) :
    Tendsto (perp d) atTop (𝓝 (ties d : ℝ)) := by
  have hn := ties_pos hd
  have h : entropy (nearest d) = log (ties d) := by
    have he (i : ι) : nearest d i * log (nearest d i) =
        if d i = 0 then (ties d : ℝ)⁻¹ * (-log (ties d)) else 0 := by
      by_cases hi : d i = 0 <;> simp [nearest, hi, log_inv]
    unfold entropy
    simp only [he, ← sum_filter, sum_const, nsmul_eq_mul]
    change -((ties d : ℝ) * ((ties d : ℝ)⁻¹ * _)) = _
    rw [← mul_assoc, mul_inv_cancel₀ hn.ne', one_mul, neg_neg]
  have ht : Tendsto (fun b => entropy (soft d b)) atTop (𝓝 (entropy (nearest d))) := by
    apply Tendsto.neg
    exact tendsto_finset_sum _ (fun i _ => continuous_mul_log.continuousAt.tendsto.comp
      (soft_limit hd i))
  have hr := continuous_exp.continuousAt.tendsto.comp ht
  rw [h, exp_log hn] at hr
  exact hr

/-- Include the zero-width limit as well as beta = 0 (infinite width). -/
def attainable (d : ι → ℝ) (k : ℝ) :=
  k = (ties d : ℝ) ∨ ∃ b : ℝ, 0 ≤ b ∧ perp d b = k

private theorem finite_bounds (hd : Centered d) (hb : 0 ≤ b) :
    (ties d : ℝ) ≤ perp d b ∧ perp d b ≤ Fintype.card ι := by
  constructor
  · apply le_of_tendsto (perp_limit hd)
    exact (eventually_ge_atTop b).mono fun _ hv => perp_antitone d hb (hb.trans hv) hv
  · rw [← at_zero d]
    exact perp_antitone d (Set.mem_Ici.mpr le_rfl) hb hb

theorem feasible (hd : Centered d) :
    attainable d k ↔ (ties d : ℝ) ≤ k ∧ k ≤ Fintype.card ι := by
  constructor
  · rintro (rfl | ⟨b,hb,rfl⟩)
    · exact ⟨le_rfl, (finite_bounds hd (b := 0) le_rfl).1.trans (at_zero d).le⟩
    · exact finite_bounds hd hb
  · rintro ⟨hl,hu⟩
    rcases hl.eq_or_lt with h|h
    · exact Or.inl h.symm
    obtain ⟨t,ht,ht'⟩ := ((eventually_ge_atTop (0:ℝ)).and
      ((perp_limit hd).eventually_lt_const h)).exists
    rw [← at_zero d] at hu
    obtain ⟨b,hb,hb'⟩ := intermediate_value_Icc' ht (perp_continuous d).continuousOn
      (show k ∈ Set.Icc (perp d t) (perp d 0) from ⟨ht'.le,hu⟩)
    exact Or.inr ⟨b,hb.1,hb'⟩

theorem unique_fit (hd : Centered d) (hl : (ties d : ℝ) < k) (hu : k < Fintype.card ι) :
    ∃! b : ℝ, 0 < b ∧ perp d b = k := by
  have hn : ∃ i, 0 < d i := by
    by_contra! h
    have hz : ∀ i, d i = 0 := fun i => le_antisymm (h i) (hd.nn i)
    simp [ties, hz] at hl
    exact (not_lt.mpr hu.le) hl
  rcases (feasible hd).mpr ⟨hl.le,hu.le⟩ with h | ⟨b,hb,he⟩
  · exact (hl.ne h.symm).elim
  have hpos : 0 < b := hb.lt_of_ne (by rintro rfl; rw [at_zero] at he; exact hu.ne he.symm)
  exact ⟨b, ⟨hpos,he⟩, fun _ h => (perp_strict hd hn).injOn h.1.le hb (h.2.trans he.symm)⟩

theorem finite_interior (hd : Centered d) (hn : ∃ i, 0 < d i) (hb : 0 < b) :
    (ties d : ℝ) < perp d b ∧ perp d b < Fintype.card ι := by
  have hs := perp_strict hd hn
  have hc : b < b+1 := by linarith
  refine ⟨(finite_bounds hd (hb.le.trans hc.le)).1.trans_lt
    (hs hb.le (hb.le.trans hc.le) hc), ?_⟩
  rw [← at_zero d]
  exact hs (Set.mem_Ici.mpr le_rfl) hb.le hb

/-- All rows have the same number of non-self candidates and fit independently. -/
theorem common_target {n : ℕ} (hn : 2 ≤ n) (rows : Fin n → Fin (n-1) → ℝ)
    (hd : ∀ i, Centered (rows i)) (k : ℝ) :
    letI : Nonempty (Fin (n-1)) := ⟨⟨0, by omega⟩⟩
    let counts := univ.image fun i => ties (rows i)
    let h : counts.Nonempty := ⟨_, mem_image_of_mem _ (mem_univ (⟨0,by omega⟩ : Fin n))⟩
    (∀ i, attainable (rows i) k) ↔ (counts.max' h : ℝ) ≤ k ∧ k ≤ ↑(n - 1 : ℕ) := by
  letI : Nonempty (Fin (n-1)) := ⟨⟨0, by omega⟩⟩
  dsimp only
  constructor
  · intro ha
    refine ⟨?_, by simpa using ((feasible (hd ⟨0,by omega⟩)).mp (ha _)).2⟩
    generalize_proofs h
    have hx := max'_mem _ h
    obtain ⟨i,_,hi⟩ := mem_image.mp hx
    rw [← hi]
    exact ((feasible (hd i)).mp (ha i)).1
  · rintro ⟨hl,hu⟩ i
    apply (feasible (hd i)).mpr
    refine ⟨le_trans ?_ hl, by simpa using hu⟩
    exact Nat.cast_le.mpr (le_max' _ _ (mem_image_of_mem (fun j => ties (rows j)) (mem_univ i)))

/-- Convert the unique positive inverse temperature back to a bandwidth. -/
theorem unique_width (hd : Centered d) (hl : (ties d : ℝ) < k) (hu : k < Fintype.card ι) :
    ∃! s : ℝ, 0 < s ∧ perp d (1 / (2*s^2)) = k := by
  obtain ⟨b,⟨hb,he⟩,uniq⟩ := unique_fit hd hl hu
  let s := Real.sqrt (1 / (2*b))
  have hs : 0 < s := Real.sqrt_pos.2 (by positivity)
  have hs' : s^2 = 1 / (2*b) := Real.sq_sqrt (by positivity)
  have inv : 1 / (2*s^2) = b := by rw [hs']; field_simp
  refine ⟨s, ⟨hs, by rw [inv,he]⟩, ?_⟩
  rintro t ⟨ht,ht'⟩
  have hh := uniq (1 / (2*t^2)) ⟨by positivity,ht'⟩
  rw [← inv, one_div, one_div, inv_inj] at hh
  nlinarith

end KL
