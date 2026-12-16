import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import DTM.TopoAE
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace KL
open Finset Real
variable {ι : Type} [Fintype ι]

structure Prob (p : ι → ℝ) : Prop where
  pos : ∀ i, 0 < p i
  total : ∑ i, p i = 1

def divg (p q : ι → ℝ) := ∑ i, p i * (log (p i) - log (q i))
def l1 (p q : ι → ℝ) := ∑ i, |p i - q i|

variable {p q : ι → ℝ}

private def mix (p q : ι → ℝ) (t : ℝ) (i : ι) := p i - t * (p i - q i)

private theorem mixed (hp : Prob p) (hq : Prob q) {t : ℝ} (ht : t ∈ Set.Icc (0:ℝ) 1) :
    Prob (mix p q t) := by
  constructor
  · intro i
    unfold mix
    by_cases h : p i ≤ q i
    · nlinarith [hp.pos i, ht.1]
    · nlinarith [hq.pos i, ht.2]
  · simp only [mix, sum_sub_distrib, ← mul_sum, hp.total, hq.total]
    ring

private theorem second_bound (p q : ι → ℝ) {r : ι → ℝ} (hr : Prob r) :
    l1 p q ^ 2 ≤ ∑ i, (p i - q i)^2 / r i := by
  let d := l1 p q
  have h (i : ι) : 2 * d * |p i - q i| - d^2 * r i ≤ (p i - q i)^2 / r i := by
    rw [le_div_iff₀ (hr.pos i)]
    have he := sq_nonneg (|p i - q i| - d * r i)
    rw [sub_sq, sq_abs] at he
    linarith
  have hh := sum_le_sum (s := univ) (fun i _ => h i)
  rw [sum_sub_distrib, ← mul_sum, ← mul_sum, hr.total] at hh
  change 2 * d * d - d ^ 2 * 1 ≤ _ at hh
  change d^2 ≤ _
  linarith

/-- Finite Pinsker inequality in nats. Differentiate along the segment from p to q. -/
theorem pinsker (hp : Prob p) (hq : Prob q) : l1 p q ^ 2 / 2 ≤ divg p q := by
  let D := l1 p q
  let F := fun t => divg p (mix p q t) - t^2 * D^2 / 2
  let G := fun t => t * ((∑ i, (p i - q i)^2 / mix p q t i) - D^2)
  have diff (t : ℝ) (ht : t ∈ Set.Icc (0:ℝ) 1) : HasDerivAt F (G t) t := by
    have hm := mixed hp hq ht
    have hd (i : ι) : HasDerivAt (fun u => p i * (log (p i) - log (mix p q u i)))
        ((p i - q i) + t * ((p i - q i)^2 / mix p q t i)) t := by
      have ha : HasDerivAt (fun u => mix p q u i) (-(p i - q i)) t := by
        simpa [mix] using (((hasDerivAt_id' t).mul_const (p i - q i)).const_sub (p i))
      convert ((ha.log (hm.pos i).ne').const_sub (log (p i))).const_mul (p i) using 1
      have h := (hm.pos i).ne'
      field_simp
      unfold mix
      ring
    have hs := HasDerivAt.fun_sum (u := univ) (fun i _ => hd i)
    rw [sum_add_distrib, sum_sub_distrib, hp.total, hq.total, ← mul_sum] at hs
    convert hs.sub ((((hasDerivAt_id' t).pow 2).mul_const (D^2)).div_const 2) using 1
    unfold G
    ring
  have mono : MonotoneOn F (Set.Icc (0:ℝ) 1) := by
    apply monotoneOn_of_hasDerivWithinAt_nonneg (f' := G) (convex_Icc 0 1)
    · exact fun t ht => (diff t ht).continuousAt.continuousWithinAt
    · exact fun t ht => (diff t (interior_subset ht)).hasDerivWithinAt
    · intro t ht
      have hi := interior_subset ht
      exact mul_nonneg hi.1 (sub_nonneg.mpr (second_bound p q (mixed hp hq hi)))
  have he := mono (Set.left_mem_Icc.mpr zero_le_one) (Set.right_mem_Icc.mpr zero_le_one) zero_le_one
  have h0 : mix p q 0 = p := by ext i; simp [mix]
  have h1 : mix p q 1 = q := by ext i; simp [mix]
  have hself : divg p p = 0 := by simp [divg]
  simpa [F, h0, h1, hself, D, sub_nonneg] using he

theorem nonneg (hp : Prob p) (hq : Prob q) : 0 ≤ divg p q :=
  (div_nonneg (sq_nonneg _) (by norm_num)).trans (pinsker hp hq)

theorem pos_of_ne (hp : Prob p) (hq : Prob q) (h : p ≠ q) : 0 < divg p q := by
  obtain ⟨i,hi⟩ := Function.ne_iff.mp h
  have hd : 0 < l1 p q :=
    sum_pos' (fun _ _ => abs_nonneg _) ⟨i, mem_univ _, abs_pos.mpr (sub_ne_zero.mpr hi)⟩
  exact (by positivity : 0 < l1 p q ^ 2 / 2).trans_le (pinsker hp hq)

open DTM
variable {n : ℕ}

theorem mass_prob {f : Fin n → ℝ} (hn : 0 < n) (hf : ∀ i, 0 < f i) : Prob (mass f) := by
  letI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have ht := sum_pos (s := univ) (fun i _ => hf i) univ_nonempty
  refine ⟨fun i => div_pos (hf i) ht, ?_⟩
  simp only [mass, div_eq_mul_inv, ← sum_mul, mul_inv_cancel₀ ht.ne']

theorem raw_upper {f g : Fin n → ℝ} {L U : ℝ} (hn : 0 < n) (hl : 0 < L)
    (hf : ∀ i, L ≤ f i ∧ f i ≤ U) (hg : ∀ i, L ≤ g i ∧ g i ≤ U) :
    divg (mass f) (mass g) ≤ l1 (mass f) (mass g) * log (U / L) := by
  letI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have fp i := hl.trans_le (hf i).1
  have gp i := hl.trans_le (hg i).1
  have ft := sum_pos (s := univ) (fun i _ => fp i) univ_nonempty
  have gt := sum_pos (s := univ) (fun i _ => gp i) univ_nonempty
  have hp := mass_prob hn fp
  have hq := mass_prob hn gp
  let p := mass f
  let q := mass g
  let c := log (∑ i, g i) - log (∑ i, f i)
  have he : divg p q + divg q p = ∑ i, (p i - q i) * (log (f i) - log (g i)) := by
    have hz : ∑ i, (p i - q i) * c = 0 := by
      rw [← sum_mul, sum_sub_distrib, hp.total, hq.total, sub_self, zero_mul]
    rw [← add_zero (∑ i, (p i - q i) * _), ← hz, ← sum_add_distrib, divg, divg,
      ← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    simp only [p, q, mass, c, log_div (fp i).ne' ft.ne', log_div (gp i).ne' gt.ne']
    ring
  have hu := (fp ⟨0, hn⟩).trans_le (hf ⟨0, hn⟩).2
  refine (le_add_of_nonneg_right (a := divg p q) (nonneg hq hp)).trans ?_
  rw [he, l1, sum_mul, log_div hu.ne' hl.ne']
  refine sum_le_sum fun i _ => ?_
  have h : |log (f i) - log (g i)| ≤ log U - log L := by
    have a := log_le_log hl (hf i).1
    have b := log_le_log hl (hg i).1
    have d := log_le_log (fp i) (hf i).2
    have e := log_le_log (gp i) (hg i).2
    rw [abs_le]
    constructor <;> linarith
  apply (le_abs_self _).trans
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left h (abs_nonneg _)

def density (σ : ℝ) (X Y : Dist n) := divg (mass (raw σ X)) (mass (raw σ Y))

/-- P1. Use the same bandwidth and the same two probability vectors as TopoAE. -/
theorem density_bounds {X Y : Dist n} {σ : ℝ} (hx : Normalized X) (hy : Normalized Y)
    (hn : 0 < n) (hs : 0 < σ) :
    topoae σ X Y ^ 2 / 2 ≤ density σ X Y ∧
    density σ X Y ≤ topoae σ X Y * log (n / floorMass n σ) := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hl : 0 < floorMass n σ := by
    unfold floorMass
    exact add_pos_of_pos_of_nonneg one_pos (mul_nonneg (sub_nonneg.mpr hn') (exp_pos _).le)
  exact ⟨pinsker (mass_prob hn fun i => hl.trans_le (raw_bounds hx hs i).1)
    (mass_prob hn fun i => hl.trans_le (raw_bounds hy hs i).1),
    raw_upper hn hl (raw_bounds hx hs) (raw_bounds hy hs)⟩

theorem same_zero {X Y : Dist n} {σ : ℝ} (hx : Normalized X) (hy : Normalized Y)
    (hn : 0 < n) (hs : 0 < σ) : density σ X Y = 0 ↔ topoae σ X Y = 0 := by
  obtain ⟨a,b⟩ := density_bounds hx hy hn hs
  constructor
  · intro h
    nlinarith
  · intro h
    rw [h] at a b
    linarith

end KL
