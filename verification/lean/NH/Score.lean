import LCMC.Score
import Mathlib.Algebra.BigOperators.Ring.Finset

/-! Neighborhood Hit on a fixed projected ranking with one label per row. -/
namespace NH
open Finset TNC
open LCMC (Rows Domain top_size candidates byIndex)
variable {n k : ℕ} {i : Fin n} {C D : Type} [DecidableEq C]

def members (L : Fin n → C) (c : C) := univ.filter fun j => L j = c

def hits (k : ℕ) (L : Fin n → C) (a : Row i) :=
  (top k a).filter fun j => L j = L i

def fraction (k : ℕ) (L : Fin n → C) (a : Row i) : ℚ := (hits k L a).card / (k : ℚ)

def globalScore (k : ℕ) (L : Fin n → C) (Y : Rows n) := mean fun i => fraction k L (Y i)

/-- P1. There are n - s nonmatches and s - 1 matches available. -/
theorem class_bounds (h : Domain n k) (L : Fin n → C) (a : Row i) :
    let s := (members L (L i)).card
    ((k - (n - s) : ℕ) : ℚ) / k ≤ fraction k L a ∧
      fraction k L a ≤ (min k (s - 1) : ℕ) / (k : ℚ) := by
  let A := members L (L i)
  have he : hits k L a = top k a ∩ A := by ext j; simp [hits, A, members]
  have hi : i ∈ A := by simp [A, members]
  have hs : hits k L a ⊆ A.erase i := by
    intro j hj
    rw [he, mem_inter] at hj
    exact mem_erase.mpr ⟨(mem_erase.mp (candidates k a hj.1)).1, hj.2⟩
  have ha := card_le_card hs
  rw [card_erase_of_mem hi] at ha
  have hb : (hits k L a).card ≤ k := (card_filter_le _ _).trans (top_size h a).le
  have hc := card_le_univ (top k a ∪ A)
  rw [Fintype.card_fin] at hc
  have hd := card_union_add_card_inter (top k a) A
  rw [← he, top_size h] at hd
  have hk : (0 : ℚ) < k := by exact_mod_cast h.pos
  dsimp only [fraction]
  rw [div_le_div_iff_of_pos_right hk, div_le_div_iff_of_pos_right hk, Nat.cast_le, Nat.cast_le]
  change k - (n - A.card) ≤ _ ∧ _ ≤ min k (A.card - 1)
  exact ⟨by omega, le_min hb ha⟩

theorem unit_interval (h : Domain n k) (L : Fin n → C) (a : Row i) :
    0 ≤ fraction k L a ∧ fraction k L a ≤ 1 := by
  have hk : (0 : ℚ) < k := by exact_mod_cast h.pos
  unfold fraction
  constructor
  · exact div_nonneg (Nat.cast_nonneg _) hk.le
  rw [div_le_iff₀ hk, one_mul, Nat.cast_le]
  exact (card_filter_le _ _).trans (top_size h a).le

theorem bounds (h : Domain n k) (L : Fin n → C) (Y : Rows n) :
    0 ≤ globalScore k L Y ∧ globalScore k L Y ≤ 1 := by
  letI : Nonempty (Fin n) := ⟨⟨k, h.lt⟩⟩
  exact mean_bounds fun i => unit_interval h L (Y i)

/-- P2. The conditions concern every directed neighbor edge. -/
theorem perfect_iff (h : Domain n k) (L : Fin n → C) (Y : Rows n) :
    globalScore k L Y = 1 ↔ ∀ i, ∀ j ∈ top k (Y i), L j = L i := by
  letI : Nonempty (Fin n) := ⟨⟨k, h.lt⟩⟩
  have hk : (0 : ℚ) < k := by exact_mod_cast h.pos
  rw [globalScore, mean_perfect (fun i => (unit_interval h L (Y i)).2)]
  apply forall_congr'
  intro i
  rw [fraction, div_eq_iff hk.ne', one_mul, Nat.cast_inj]
  exact (congrArg ((hits k L (Y i)).card = ·) (top_size h (Y i)).symm).to_iff.trans
    card_filter_eq_iff

theorem zero_iff (h : Domain n k) (L : Fin n → C) (Y : Rows n) :
    globalScore k L Y = 0 ↔ ∀ i, ∀ j ∈ top k (Y i), L j ≠ L i := by
  have hk : (0 : ℚ) < k := by exact_mod_cast h.pos
  have hn : (0 : ℚ) < n := hk.trans (by exact_mod_cast h.lt)
  rw [globalScore, mean, Fintype.card_fin, div_eq_zero_iff, or_iff_left hn.ne',
    sum_eq_zero_iff_of_nonneg (fun i _ => (unit_interval h L (Y i)).1)]
  simp only [mem_univ, forall_const, fraction, div_eq_zero_iff, or_iff_left h.pos.ne',
    Nat.cast_eq_zero, card_eq_zero, hits, filter_eq_empty_iff]

theorem single_class (h : Domain n k) (c : C) (Y : Rows n) :
    globalScore k (fun _ => c) Y = 1 :=
  (perfect_iff h _ Y).mpr fun _ _ _ => rfl

theorem unique_labels (h : Domain n k) {L : Fin n → C} (hl : Function.Injective L)
    (Y : Rows n) : globalScore k L Y = 0 :=
  (zero_iff h L Y).mpr fun i _ hj he =>
    (mem_erase.mp (candidates k (Y i) hj)).1 (hl he)

/-- P4. A change of class names preserves the equality test on every edge. -/
theorem rename [DecidableEq D] (k : ℕ) (L : Fin n → C) (Y : Rows n)
    {f : C → D} (hf : Function.Injective f) :
    globalScore k (f ∘ L) Y = globalScore k L Y := by
  simp only [globalScore, fraction, hits, Function.comp_apply, hf.eq_iff]

theorem membership_invariance (L : Fin n → C) {Y Z : Rows n}
    (hs : ∀ i, top k (Y i) = top k (Z i)) :
    globalScore k L Y = globalScore k L Z := by
  simp only [globalScore, fraction, hits, hs]

/-- The runner accepts an original array, but only the projection determines ranks. -/
def evaluate {X : Type} [LinearOrder D] (k : ℕ) (L : Fin n → C)
    (_original : X) (projection : Matrix n D) :=
  globalScore k L (byIndex projection)

theorem original_independence {X X' : Type} [LinearOrder D] (k : ℕ) (L : Fin n → C)
    (x : X) (x' : X') (projection : Matrix n D) :
    evaluate k L x projection = evaluate k L x' projection := rfl

end NH
