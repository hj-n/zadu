import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Data.Finset.Powerset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-! Label T&C on unordered pairs of observed labels. -/
namespace LTNC
open Finset
variable {R : Type} [Field R] [LinearOrder R] [IsStrictOrderedRing R]

/-- Recode the K labels as 0 through K - 1. Each two-element subset occurs once. -/
def pairs (K : ℕ) := (range K).powersetCard 2

theorem pair_count (K : ℕ) : (pairs K).card = K.choose 2 := by
  simp [pairs, card_powersetCard]

abbrev Scores (R : Type) := Finset ℕ → R

def loss (K : ℕ) (x y : Scores R) : R :=
  ∑ p ∈ pairs K, max (x p - y p) 0

def score (K : ℕ) (x y : Scores R) : R :=
  1 - loss K x y / ((pairs K).card : R)

def charged (K : ℕ) (x y : Scores R) :=
  (pairs K).filter (fun p => y p < x p)

def bounded (K : ℕ) (x : Scores R) := ∀ p ∈ pairs K, 0 ≤ x p ∧ x p ≤ 1

variable {K : ℕ} {x y : Scores R}

/-- Each charged pair costs at most one. All other terms are zero. -/
theorem loss_le_count (hx : bounded K x) (hy : bounded K y) :
    loss K x y ≤ ((charged K x y).card : R) := by
  have he : loss K x y = ∑ p ∈ charged K x y, max (x p - y p) 0 := by
    refine (sum_subset (filter_subset _ _) ?_).symm
    intro p hp hn
    have h : ¬ y p < x p := fun h => hn (mem_filter.mpr ⟨hp, h⟩)
    exact max_eq_right (sub_nonpos.mpr (le_of_not_gt h))
  rw [he]
  refine (sum_le_sum (g := fun _ => (1 : R)) ?_).trans (by simp)
  intro p hp
  have h := (mem_filter.mp hp).1
  exact max_le ((sub_le_self _ (hy p h).1).trans (hx p h).2) zero_le_one

omit [Field R] [IsStrictOrderedRing R] in
/-- A pair cannot lose separation in both directions. -/
theorem count_budget (K : ℕ) (x y : Scores R) :
    (charged K x y).card + (charged K y x).card ≤ (pairs K).card := by
  have hd : Disjoint (charged K x y) (charged K y x) :=
    disjoint_left.mpr fun _ hp hq => lt_asymm (mem_filter.mp hp).2 (mem_filter.mp hq).2
  rw [← card_union_of_disjoint hd]
  exact card_le_card (union_subset (filter_subset _ _) (filter_subset _ _))

private theorem score_le_one (K : ℕ) (x y : Scores R) : score K x y ≤ 1 :=
  sub_le_self _ (div_nonneg (sum_nonneg fun _ _ => le_max_right _ _) (Nat.cast_nonneg _))

private theorem lower (hp : (0 : R) < (pairs K).card) (hx : bounded K x) (hy : bounded K y) :
    1 - ((charged K x y).card : R) / (pairs K).card ≤ score K x y :=
  sub_le_sub_left (div_le_div_of_nonneg_right (loss_le_count hx hy) hp.le) _

/-- P1. The integer numerator (P + 1) / 2 is the ceiling of half the pair count. -/
theorem joint_bounds (hK : 2 ≤ K) (hx : bounded K x) (hy : bounded K y) :
    let P := K.choose 2
    let LT := score K x y
    let LC := score K y x
    (0 ≤ LT ∧ LT ≤ 1) ∧ (0 ≤ LC ∧ LC ≤ 1) ∧
    1 ≤ LT + LC ∧ (↑((P + 1) / 2 : ℕ) : R) / P ≤ max LT LC := by
  dsimp only
  rw [← pair_count]
  have hpos : 0 < (pairs K).card := by
    rw [pair_count]
    exact Nat.choose_pos hK
  have hp : (0 : R) < (pairs K).card := by exact_mod_cast hpos
  have hb := count_budget K x y
  have hb' : ((charged K x y).card : R) + (charged K y x).card ≤ (pairs K).card := by
    exact_mod_cast hb
  have hsum : 1 ≤ score K x y + score K y x := by
    have he : (((charged K x y).card : R) + (charged K y x).card) / (pairs K).card ≤ 1 := by
      rwa [div_le_iff₀ hp, one_mul]
    rw [add_div] at he
    linarith [lower hp hx hy, lower hp hy hx]
  have ht := score_le_one K x y
  have hc := score_le_one K y x
  refine ⟨⟨by linarith, ht⟩, ⟨by linarith, hc⟩, hsum, ?_⟩
  have half (m : ℕ) (hm : 2 * m ≤ (pairs K).card) :
      (↑(((pairs K).card + 1) / 2 : ℕ) : R) / (pairs K).card ≤ 1 - (m : R) / (pairs K).card := by
    rw [le_sub_iff_add_le, ← add_div, div_le_iff₀ hp, one_mul]
    exact_mod_cast (show ((pairs K).card + 1) / 2 + m ≤ (pairs K).card by omega)
  by_cases h : 2 * (charged K x y).card ≤ (pairs K).card
  · exact le_max_of_le_left ((half _ h).trans (lower hp hx hy))
  · exact le_max_of_le_right ((half _ (by omega)).trans (lower hp hy hx))

end LTNC
