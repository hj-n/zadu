import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Max
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace GI
open Finset
variable {ι : Type} [Fintype ι]

def term (f p q : ℝ) := max p q * |(q - p) / max (max p q) f|

def score (f : ℝ) (p q : ι → ℝ) :=
  (∑ i, term f (p i) (q i)) / ∑ i, max (p i) (q i)

def tv (p q : ι → ℝ) := (∑ i, |q i - p i|) / 2

def transform (v : ℝ) := 2 * v / (1 + v)

structure Shares (p q : ι → ℝ) : Prop where
  nn : ∀ i, 0 ≤ p i
  pos : ∀ i, 0 < q i
  left : ∑ i, p i = 1
  right : ∑ i, q i = 1

variable {p q : ι → ℝ}

theorem cancel {f a b : ℝ} (hb : 0 < b) (hf : f ≤ max a b) :
    term f a b = |b - a| := by
  have hw : 0 < max a b := lt_of_lt_of_le hb (le_max_right _ _)
  rw [term, max_eq_left hf, abs_div, abs_of_pos hw, mul_div_cancel₀ _ hw.ne']

theorem attenuate (f a b : ℝ) (hb : 0 < b) :
    0 ≤ term f a b ∧ term f a b ≤ |b - a| := by
  have hw : 0 < max a b := lt_of_lt_of_le hb (le_max_right _ _)
  have hd : 0 < max (max a b) f := lt_of_lt_of_le hw (le_max_left _ _)
  unfold term
  refine ⟨mul_nonneg hw.le (abs_nonneg _), ?_⟩
  rw [abs_div, abs_of_pos hd, ← mul_div_assoc, div_le_iff₀ hd, mul_comm]
  exact mul_le_mul_of_nonneg_left (le_max_left _ _) (abs_nonneg _)

theorem weight_sum (h : Shares p q) : ∑ i, max (p i) (q i) = 1 + tv p q := by
  have he (a b : ℝ) : 2 * max a b = a + b + |b - a| := by
    rcases le_total a b with h | h
    · rw [max_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]
      ring
    · rw [max_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]
      ring
  have hs := sum_congr (s₁ := univ) rfl fun i _ => he (p i) (q i)
  rw [← mul_sum, sum_add_distrib, sum_add_distrib, h.left, h.right] at hs
  unfold tv
  linarith

theorem tv_nonneg (p q : ι → ℝ) : 0 ≤ tv p q :=
  div_nonneg (sum_nonneg fun _ _ => abs_nonneg _) (by norm_num)

theorem identity (h : Shares p q) : score 0 p q = transform (tv p q) := by
  have he (i : ι) := cancel (h.pos i) ((h.pos i).le.trans (le_max_right (p i) _))
  simp only [score, he, weight_sum h, transform]
  unfold tv
  ring

theorem floor_bound (h : Shares p q) (f : ℝ) :
    0 ≤ score f p q ∧ score f p q ≤ score 0 p q := by
  have hd : 0 < ∑ i, max (p i) (q i) := by
    rw [weight_sum h]
    linarith [tv_nonneg p q]
  refine ⟨div_nonneg (sum_nonneg fun i _ => (attenuate f _ _ (h.pos i)).1) hd.le,
    div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) hd.le⟩
  rw [cancel (h.pos i) ((h.pos i).le.trans (le_max_right (p i) _))]
  exact (attenuate f _ _ (h.pos i)).2

/-- Each triangle contributes at least a * pᵢ to the overlap when qᵢ ≥ a. -/
theorem tv_bound (h : Shares p q) {a : ℝ} (ha : ∀ i, a ≤ q i) :
    tv p q ≤ 1 - a := by
  have he (i : ι) : |q i - p i| ≤ p i + q i - 2 * a * p i := by
    have hp : p i ≤ 1 := h.left ▸ single_le_sum (f := p) (fun j _ => h.nn j) (mem_univ i)
    have hq : q i ≤ 1 := h.right ▸ single_le_sum (f := q) (fun j _ => (h.pos j).le) (mem_univ i)
    have h₁ := mul_le_mul_of_nonneg_right ((ha i).trans hq) (h.nn i)
    have h₂ := (mul_le_mul_of_nonneg_right (ha i) (h.nn i)).trans
      (mul_le_of_le_one_right (h.pos i).le hp)
    rw [abs_le]
    constructor <;> linarith
  have hs := sum_le_sum (s := univ) fun i _ => he i
  rw [sum_sub_distrib, sum_add_distrib, ← mul_sum, h.left, h.right] at hs
  unfold tv
  linarith

/-- P2. The minimum projected share controls both versions of the score. -/
theorem bounds [Nonempty ι] (h : Shares p q) (f : ℝ) :
    ∃ k : ι, (∀ i, q k ≤ q i) ∧ score 0 p q = transform (tv p q) ∧
      0 ≤ score f p q ∧ score f p q ≤ score 0 p q ∧
      score 0 p q ≤ 2 * (1 - q k) / (2 - q k) ∧ 2 * (1 - q k) / (2 - q k) < 1 := by
  obtain ⟨k, _, hk⟩ := exists_min_image univ q univ_nonempty
  have ha (i : ι) := hk i (mem_univ i)
  have hv := tv_bound h ha
  have hn := tv_nonneg p q
  have hd : 0 < 2 - q k := by linarith
  refine ⟨k, ha, identity h, (floor_bound h f).1, (floor_bound h f).2, ?_, ?_⟩
  · rw [identity h, transform, div_le_div_iff₀ (by linarith) hd]
    nlinarith
  · rw [div_lt_iff₀ hd]
    linarith [h.pos k]

end GI
