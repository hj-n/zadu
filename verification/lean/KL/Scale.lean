import KL.Perplexity
import Mathlib.Algebra.BigOperators.Fin

namespace KL.Scale
open Finset
abbrev Id := Fin 6
abbrev Pair := Id × Id

def edges : Finset Pair := univ.filter (fun ij => ij.1 ≠ ij.2)
def count (ij : Pair) : ℕ := if ij.1.val / 2 = ij.2.val / 2 then 100 else 1
def y (i : Id) : ℤ := #[0,11,13,14,16,17][i.val]!
def distSq (e : Pair) : ℤ := (y e.1 - y e.2)^2

def student {R : Type} [Field R] (t : R) (e : Pair) := 1 / (1 + t^2 * (distSq e : R))
def output {R : Type} [Field R] (t : R) (e : Pair) :=
  student t e / ∑ j ∈ edges, student t j
def likelihood {R : Type} [Field R] (t : R) :=
  ∏ e ∈ edges, (output t e) ^ count e

set_option maxHeartbeats 8000000 in
set_option maxRecDepth 8192 in
theorem comparisons :
    likelihood (1/25 : ℚ) < likelihood (2/25 : ℚ) ∧
    likelihood (2/5 : ℚ) < likelihood (2/25 : ℚ) ∧
    likelihood (2/5 : ℚ) < likelihood (4/5 : ℚ) ∧
    likelihood (1 : ℚ) < likelihood (4/5 : ℚ) := by
  decide +kernel

/-- Three pairs of points 2 e_g ± e_(g+3). -/
def x (i j : Id) : ℤ :=
  if j.val = i.val / 2 then 2 else
  if j.val = i.val / 2 + 3 then (if i.val % 2 = 0 then 1 else -1) else 0
def inputSq (e : Pair) : ℤ := ∑ j, (x e.1 j - x e.2 j)^2

/-- Slot zero is the partner. The other four IDs fill slots one through four. -/
def slot (e : Pair) : Fin 5 :=
  if e.1.val / 2 = e.2.val / 2 then 0 else
    ⟨(if e.2.val / 2 < e.1.val / 2 then e.2.val + 1 else e.2.val - 1) % 5,
      Nat.mod_lt _ (by decide)⟩

set_option maxHeartbeats 6000000 in
set_option maxRecDepth 8192 in
theorem geometry :
    (∀ i : Id, ∀ k : Fin 5, ∃! j : Id, i ≠ j ∧ slot (i,j) = k) ∧
    (∀ e ∈ edges, inputSq e = if slot e = 0 then 4 else 10) ∧
    (∀ e ∈ edges, count e = (if slot e = 0 then 100 else 1) ∧
      count e = (if slot e.swap = 0 then 100 else 1)) ∧
    (∑ e ∈ edges, count e) = 624 := by
  simp only [ExistsUnique]
  decide +kernel

noncomputable section
open Real

def gaps (i : Fin 5) : ℝ := if i = 0 then 0 else 6
def beta := log 100 / 6
def target := perp gaps beta
def cond (e : Pair) := soft gaps beta (slot e)
def joint (e : Pair) := (cond e + cond e.swap) / 12

theorem input_row (e : Pair) (h : e ∈ edges) :
    (inputSq e : ℝ) - 4 = gaps (slot e) := by
  rw [geometry.2.1 e h, gaps]
  split <;> norm_num

theorem fitted (i : Fin 5) : soft gaps beta i = (if i = 0 then 100 else 1) / 104 := by
  have he (j : Fin 5) : exp (-(beta * gaps j)) = if j = 0 then 1 else 1 / 100 := by
    by_cases h : j = 0
    · simp [gaps,h]
    · simp only [gaps, if_neg h, beta, div_mul_cancel₀ _ (by norm_num : (6:ℝ) ≠ 0),
        exp_neg, exp_log (by norm_num : (0:ℝ) < 100), one_div]
  unfold soft Z
  simp_rw [he]
  by_cases h : i = 0 <;> norm_num [Fin.sum_univ_succ, h]

theorem interior_target :
    1 < target ∧ target < 5 ∧
    (∃! b : ℝ, 0 < b ∧ perp gaps b = target) := by
  have hd : Centered gaps := ⟨fun i => by unfold gaps; split <;> norm_num, ⟨0, by simp [gaps]⟩⟩
  have hp : ∃ i, 0 < gaps i := ⟨1,by norm_num [gaps]⟩
  have hb : 0 < beta := div_pos (log_pos (by norm_num)) (by norm_num)
  obtain ⟨l,u⟩ := finite_interior hd hp hb
  have ht : ties gaps = 1 := by
    have hh : univ.filter (fun i => gaps i = 0) = {0} := by ext i; simp [gaps]
    rw [ties, hh, card_singleton]
  refine ⟨?_, ?_, unique_fit hd l u⟩
  · simpa [ht, target] using l
  · simpa [target] using u

theorem joint_eq (e : Pair) (h : e ∈ edges) : joint e = (count e : ℝ) / 624 := by
  have ha := geometry.2.2.1 e h
  have he (k : Fin 5) (hk : count e = if k = 0 then 100 else 1) :
      soft gaps beta k = (count e : ℝ)/104 := by
    rw [fitted, hk]
    split <;> norm_num
  unfold joint cond
  rw [he _ ha.1, he _ ha.2]
  ring

def objective (t : ℝ) :=
  ∑ e ∈ edges, joint e * (log (joint e) - log (output t e))

private theorem spos (t : ℝ) (e : Pair) : 0 < student t e := by
  unfold student distSq
  push_cast
  positivity

private theorem sumpos (t : ℝ) : 0 < ∑ j ∈ edges, student t j :=
  sum_pos (fun i _ => spos t i) ⟨(0,1),by decide⟩

private theorem opos (t : ℝ) (e : Pair) : 0 < output t e :=
  div_pos (spos t e) (sumpos t)

theorem objective_continuous : Continuous objective := by
  have hs (e : Pair) : Continuous (fun t : ℝ => student t e) := by
    unfold student distSq
    push_cast
    exact continuous_const.div (by fun_prop) (fun t => by positivity)
  have hc : Continuous (fun t : ℝ => ∑ j ∈ edges, student t j) :=
    continuous_finset_sum _ (fun j _ => hs j)
  exact continuous_finset_sum _ (fun i _ => continuous_const.mul (continuous_const.sub
    (((hs i).div hc (fun t => (sumpos t).ne')).log (fun t => (opos t i).ne'))))

theorem log_likelihood (t : ℝ) :
    objective t = (∑ e ∈ edges, joint e * log (joint e)) - log (likelihood t) / 624 := by
  unfold objective likelihood
  rw [log_prod _ _ (fun e _ => pow_ne_zero _ (opos t e).ne'), div_eq_mul_inv,
    sum_mul, ← sum_sub_distrib]
  refine sum_congr rfl fun e he => ?_
  rw [log_pow, joint_eq e he]
  ring

theorem lift_likelihood (t : ℚ) : ((likelihood t : ℚ) : ℝ) = likelihood (t : ℝ) := by
  unfold likelihood output student
  push_cast
  rfl

private theorem reverse_comparison {a b : ℚ} (h : likelihood a < likelihood b) :
    objective (b : ℝ) < objective (a : ℝ) := by
  have hh : ((likelihood a : ℚ) : ℝ) < ((likelihood b : ℚ) : ℝ) := by exact_mod_cast h
  rw [lift_likelihood, lift_likelihood] at hh
  have hp : 0 < likelihood (a : ℝ) := prod_pos fun i _ => pow_pos (opos _ i) _
  rw [log_likelihood, log_likelihood]
  exact sub_lt_sub_left (div_lt_div_of_pos_right (log_lt_log hp hh) (by norm_num)) _

open Set Filter Topology

private theorem valley {a b c : ℝ} (hab : a < b) (hbc : b < c)
    (hl : objective b < objective a) (hr : objective b < objective c) :
    ∃ t ∈ Set.Ioo a c, IsLocalMin objective t := by
  obtain ⟨t,ht,hm⟩ := isCompact_Icc.exists_isMinOn
    (show (Icc a c).Nonempty from ⟨b,hab.le,hbc.le⟩) objective_continuous.continuousOn
  have he : objective t ≤ objective b := hm ⟨hab.le,hbc.le⟩
  have ha := ht.1.lt_of_ne (by rintro rfl; exact hl.not_ge he)
  have hc := ht.2.lt_of_ne (by rintro rfl; exact hr.not_ge he)
  exact ⟨t, ⟨ha,hc⟩, hm.isLocalMin (Icc_mem_nhds ha hc)⟩

/-- A higher objective strictly between two lower values rules out a single valley. -/
theorem barrier :
    max (objective (2/25)) (objective (4/5)) < objective (2/5) := by
  exact max_lt (by simpa using reverse_comparison comparisons.2.1)
    (by simpa using reverse_comparison comparisons.2.2.1)

/-- P3. Two disjoint positive open intervals each contain a local minimum. -/
theorem two_minima :
    (∃ t ∈ Set.Ioo (1/25) (2/5), IsLocalMin objective t) ∧
    (∃ t ∈ Set.Ioo (2/5) 1, IsLocalMin objective t) := by
  obtain ⟨ha,hb,hc,hd⟩ := comparisons
  constructor
  · apply valley (a := 1/25) (c := 2/5) (b := 2/25) (by norm_num) (by norm_num)
    · simpa only [Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] using reverse_comparison ha
    · simpa only [Rat.cast_div, Rat.cast_ofNat] using reverse_comparison hb
  · apply valley (a := 2/5) (c := 1) (b := 4/5) (by norm_num) (by norm_num)
    · simpa only [Rat.cast_div, Rat.cast_ofNat] using reverse_comparison hc
    · simpa only [Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] using reverse_comparison hd

end
end KL.Scale
