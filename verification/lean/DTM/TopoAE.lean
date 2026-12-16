import Mathlib.Analysis.Complex.Exponential
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! All matrix entries are squared distances divided by the squared diameter. -/
noncomputable section
namespace DTM
open Finset
variable {n : ℕ} {σ : ℝ}

abbrev Dist (n : ℕ) := Fin n → Fin n → ℝ

structure Normalized (D : Dist n) : Prop where
  self : ∀ i, D i i = 0
  bounds : ∀ i j, 0 ≤ D i j ∧ D i j ≤ 1

def floorMass (n : ℕ) (σ : ℝ) : ℝ :=
  1 + (n - 1 : ℝ) * Real.exp (-1 / σ)

def raw (σ : ℝ) (D : Dist n) (i : Fin n) : ℝ :=
  ∑ j, Real.exp (-D i j / σ)

def mass (f : Fin n → ℝ) (i : Fin n) := f i / ∑ j, f j

def topoae (σ : ℝ) (X Y : Dist n) : ℝ :=
  ∑ i, |mass (raw σ X) i - mass (raw σ Y) i|

def topoBound (n : ℕ) (σ : ℝ) : ℝ :=
  2 * ((n : ℝ) - floorMass n σ) / (n + floorMass n σ)

theorem raw_bounds {D : Dist n} (hd : Normalized D) (hs : 0 < σ) (i : Fin n) :
    floorMass n σ ≤ raw σ D i ∧ raw σ D i ≤ n := by
  constructor
  · have hn : 1 ≤ n := Nat.succ_le_of_lt (Nat.zero_le i.val |>.trans_lt i.isLt)
    have h := sum_le_sum (s := univ.erase i) (fun j _ =>
      Real.exp_le_exp.mpr (div_le_div_of_nonneg_right (neg_le_neg (hd.bounds i j).2) hs.le))
    rw [sum_const, nsmul_eq_mul, card_erase_of_mem (mem_univ i), card_univ,
      Fintype.card_fin, Nat.cast_sub hn, Nat.cast_one] at h
    unfold raw floorMass
    rw [← sum_erase_add _ _ (mem_univ i), hd.self, neg_zero, zero_div, Real.exp_zero, add_comm]
    exact add_le_add_right h _
  · have h := sum_le_sum (s := univ) (fun j _ => Real.exp_le_one_iff.mpr
      (div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (hd.bounds i j).1) hs.le))
    simpa [raw] using h

private theorem subset_sum {L U : ℝ} {f : Fin n → ℝ}
    (hf : ∀ i, L ≤ f i ∧ f i ≤ U) (s : Finset (Fin n)) :
    s.card * L ≤ ∑ i ∈ s, f i ∧ ∑ i ∈ s, f i ≤ s.card * U := by
  constructor
  · simpa using sum_le_sum (s := s) (fun i _ => (hf i).1)
  · simpa using sum_le_sum (s := s) (fun i _ => (hf i).2)

private theorem denominator {L U a b : ℝ} (hl : 0 < L) (hu : L ≤ U)
    (ha : 0 ≤ a) (_hb : 0 ≤ b) (hab : 0 < a + b) : 0 < a * U + b * L := by
  have h := mul_pos hab hl
  rw [add_mul] at h
  exact h.trans_le (add_le_add_right (mul_le_mul_of_nonneg_left hu ha) _)

private theorem subset_mass {L U : ℝ} {f : Fin n → ℝ} (hl : 0 < L) (hu : L ≤ U)
    (hn : 0 < n) (hf : ∀ i, L ≤ f i ∧ f i ≤ U) (s : Finset (Fin n)) :
    ∑ i ∈ s, mass f i ≤ s.card * U / (s.card * U + sᶜ.card * L) := by
  have ht : 0 < ∑ i, f i := by
    have hc : (0 : ℝ) < (univ : Finset (Fin n)).card := by simpa using hn
    exact (mul_pos hc hl).trans_le (subset_sum hf univ).1
  have hab : (0 : ℝ) < (s.card : ℝ) + sᶜ.card := by
    rw [← Nat.cast_add, card_add_card_compl, Fintype.card_fin]
    exact_mod_cast hn
  have hd := denominator hl hu (Nat.cast_nonneg _) (Nat.cast_nonneg _) hab
  simp only [mass, div_eq_mul_inv, ← sum_mul]
  rw [← div_eq_mul_inv, ← div_eq_mul_inv, div_le_div_iff₀ ht hd, ← sum_add_sum_compl s f]
  have h := mul_le_mul (subset_sum hf s).2 (subset_sum hf sᶜ).1
    (by positivity) (mul_nonneg (Nat.cast_nonneg _) (hl.le.trans hu))
  linarith

private theorem unit_mass {L U : ℝ} {f : Fin n → ℝ} (hl : 0 < L)
    (hn : 0 < n) (hf : ∀ i, L ≤ f i ∧ f i ≤ U) : ∑ i, mass f i = 1 := by
  have hc : (0 : ℝ) < (univ : Finset (Fin n)).card := by simpa using hn
  have ht := (mul_pos hc hl).trans_le (subset_sum hf univ).1
  simp only [mass, div_eq_mul_inv, ← sum_mul, mul_inv_cancel₀ ht.ne']

/-- The worst split of the two cardinalities occurs at equal sizes. -/
private theorem split_bound {L U a b : ℝ} (hl : 0 < L) (hu : L ≤ U)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : 0 < a + b) :
    a * U / (a * U + b * L) + b * U / (b * U + a * L) - 1 ≤ (U - L) / (U + L) := by
  have da := denominator hl hu ha hb hab
  have db := denominator hl hu hb ha (by linarith)
  have hU := hl.trans_le hu
  have dc : 0 < U + L := by positivity
  have he := mul_nonneg (mul_nonneg (mul_nonneg hU.le hl.le) (sub_nonneg.mpr hu))
    (sq_nonneg (a - b))
  rw [div_add_div _ _ da.ne' db.ne', div_sub_one (mul_pos da db).ne',
    div_le_div_iff₀ (mul_pos da db) dc]
  linarith only [he]

theorem normalized_l1 {L U : ℝ} {f g : Fin n → ℝ} (hl : 0 < L) (hu : L ≤ U)
    (hn : 0 < n) (hf : ∀ i, L ≤ f i ∧ f i ≤ U) (hg : ∀ i, L ≤ g i ∧ g i ≤ U) :
    ∑ i, |mass f i - mass g i| ≤ 2 * (U - L) / (U + L) := by
  let s := univ.filter fun i => mass g i ≤ mass f i
  have he : ∑ i, |mass f i - mass g i| =
      2 * ((∑ i ∈ s, mass f i) + (∑ i ∈ sᶜ, mass g i) - 1) := by
    have h₁ : ∑ i ∈ s, |mass f i - mass g i| = ∑ i ∈ s, (mass f i - mass g i) :=
      sum_congr rfl fun _ hi => abs_of_nonneg (sub_nonneg.mpr (mem_filter.mp hi).2)
    have h₂ : ∑ i ∈ sᶜ, |mass f i - mass g i| = ∑ i ∈ sᶜ, (mass g i - mass f i) := by
      refine sum_congr rfl fun i hi => ?_
      have h : mass f i < mass g i := by simpa [s] using hi
      rw [abs_of_neg (sub_neg.mpr h), neg_sub]
    rw [← sum_add_sum_compl s, h₁, h₂, sum_sub_distrib, sum_sub_distrib]
    linarith [(sum_add_sum_compl s (mass f)).trans (unit_mass hl hn hf),
      (sum_add_sum_compl s (mass g)).trans (unit_mass hl hn hg)]
  have hab : (0 : ℝ) < (s.card : ℝ) + sᶜ.card := by
    rw [← Nat.cast_add, card_add_card_compl, Fintype.card_fin]
    exact_mod_cast hn
  have h := subset_mass hl hu hn hg sᶜ
  rw [compl_compl] at h
  rw [he, mul_div_assoc]
  exact mul_le_mul_of_nonneg_left
    ((sub_le_sub (add_le_add (subset_mass hl hu hn hf s) h) (le_refl (1 : ℝ))).trans
      (split_bound hl hu (Nat.cast_nonneg _) (Nat.cast_nonneg _) hab)) (by norm_num)

/-- P1. This bound uses only the per-row interval, so it need not be sharp. -/
theorem topoae_bounds {X Y : Dist n} (hx : Normalized X) (hy : Normalized Y)
    (hn : 0 < n) (hs : 0 < σ) :
    0 ≤ topoae σ X Y ∧ topoae σ X Y ≤ topoBound n σ ∧ topoBound n σ < 2 := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hl : 0 < floorMass n σ := by
    unfold floorMass
    exact add_pos_of_pos_of_nonneg one_pos (mul_nonneg (sub_nonneg.mpr hn') (Real.exp_pos _).le)
  have hu := (raw_bounds hx hs ⟨0, hn⟩).1.trans (raw_bounds hx hs ⟨0, hn⟩).2
  refine ⟨sum_nonneg fun _ _ => abs_nonneg _, normalized_l1 hl hu hn
    (raw_bounds hx hs) (raw_bounds hy hs), ?_⟩
  unfold topoBound
  rw [div_lt_iff₀ (by linarith : 0 < (n : ℝ) + floorMass n σ)]
  linarith

end DTM
