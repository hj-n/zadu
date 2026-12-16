import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Perm
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A rank row is a permutation of 0,...,n-1. Only the anchor has rank zero. -/
namespace TNC
open Finset
variable {n k : ℕ}

structure Valid (n k : ℕ) : Prop where
  pos : 0 < k
  room : k + 1 < n

structure Row (i : Fin n) where
  rank : Fin n → ℕ
  self : rank i = 0
  lt : ∀ j, rank j < n
  inj : Function.Injective rank

variable {i : Fin n}

theorem Row.image (a : Row i) : univ.image a.rank = range n := by
  apply eq_of_subset_of_card_le
  · intro j hj
    obtain ⟨x, _, rfl⟩ := mem_image.mp hj
    exact mem_range.mpr (a.lt x)
  · simp [card_image_of_injective _ a.inj]

def top (k : ℕ) (a : Row i) : Finset (Fin n) :=
  univ.filter fun j => 0 < a.rank j ∧ a.rank j ≤ k

@[simp] theorem mem_top (a : Row i) (j : Fin n) :
    j ∈ top k a ↔ 0 < a.rank j ∧ a.rank j ≤ k := by simp [top]

theorem top_card (h : Valid n k) (a : Row i) : (top k a).card = k := by
  have he : (top k a).image a.rank = Icc 1 k := by
    ext r
    rw [mem_image, mem_Icc]
    constructor
    · rintro ⟨j, hj, rfl⟩
      exact (mem_top a j).mp hj
    · intro hr
      have hm : r ∈ univ.image a.rank := by
        rw [a.image, mem_range]
        have := h.room
        omega
      obtain ⟨j, _, rfl⟩ := mem_image.mp hm
      exact ⟨j, (mem_top a j).mpr hr, rfl⟩
  rw [← card_image_of_injective _ a.inj, he, Nat.card_Icc]
  omega

/-- All target neighbors contribute their truncated base-rank excess.
Shared neighbors contribute zero. -/
def penalty (k : ℕ) (a b : Row i) : ℕ :=
  ∑ j ∈ top k b, (a.rank j - k)

theorem penalty_zero (h : Valid n k) (a b : Row i) :
    penalty k a b = 0 ↔ top k a = top k b := by
  unfold penalty
  rw [sum_eq_zero_iff_of_nonneg (fun _ _ => Nat.zero_le _)]
  constructor
  · intro hz
    symm
    apply eq_of_subset_of_card_le _ (by rw [top_card h a, top_card h b])
    intro j hj
    have hu := hz j hj
    have hv := (mem_top b j).mp hj
    rw [mem_top]
    have hn : a.rank j ≠ 0 := by
      intro he
      have := a.inj (he.trans a.self.symm)
      subst j
      simp [b.self] at hv
    omega
  · intro he j hj
    rw [← he] at hj
    exact Nat.sub_eq_zero_of_le ((mem_top a j).mp hj).2

/-- Reversing the other rows witnesses the maximum for each fixed anchor. -/
def reverseRow (a : Row i) : Row i where
  rank j := if j = i then 0 else n - a.rank j
  self := by simp
  lt j := by
    have h := i.isLt
    have z : a.rank j = 0 → j = i := fun he => a.inj (he.trans a.self.symm)
    split <;> omega
  inj := by
    intro x y he
    have := a.lt x
    have := a.lt y
    dsimp only at he
    split_ifs at he with hx hy hy
    · exact hx.trans hy.symm
    · omega
    · omega
    · apply a.inj
      omega

/-- The excess above a threshold summed across every available rank. -/
theorem sum_tail (b : ℕ) (hb : b < n) :
    (∑ r ∈ range n, (r - b)) * 2 = (n - b) * (n - b - 1) := by
  have he : n = b + (n - b) := by omega
  conv => lhs; arg 1; arg 1; rw [he]
  rw [sum_range_add]
  have hz : (∑ r ∈ range b, (r - b)) = 0 :=
    sum_eq_zero fun j hj => Nat.sub_eq_zero_of_le (mem_range.mp hj).le
  simp only [hz, zero_add, Nat.add_sub_cancel_left]
  exact sum_range_id_mul_two _

/-- Maximum penalty written as the sum of the largest feasible rank excesses.
Every selected rank contributes at most c plus its excess above k+c. -/
def cap (n k : ℕ) := n - 1 - 2 * k

def bound (n k : ℕ) : ℕ :=
  k * cap n k + ∑ r ∈ range n, (r - (k + cap n k))

theorem bound_split (a b : Row i) (h : Valid n k) :
    bound n k = (∑ _j ∈ top k b, cap n k) +
      ∑ j : Fin n, (a.rank j - (k + cap n k)) := by
  unfold bound
  rw [sum_const, top_card h, nsmul_eq_mul, Nat.cast_id, ← a.image, sum_image a.inj.injOn]

theorem penalty_le (h : Valid n k) (a b : Row i) : penalty k a b ≤ bound n k := by
  rw [bound_split a b h]
  calc
    _ ≤ ∑ j ∈ top k b, (cap n k + (a.rank j - (k + cap n k))) := by
      apply sum_le_sum
      intros
      omega
    _ ≤ _ := by
      rw [sum_add_distrib]
      exact Nat.add_le_add_left (sum_le_sum_of_subset (subset_univ _)) _

theorem penalty_attained (h : Valid n k) (a : Row i) :
    penalty k a (reverseRow a) = bound n k := by
  rw [bound_split a (reverseRow a) h]
  have he : (∑ j : Fin n, (a.rank j - (k + cap n k))) =
      ∑ j ∈ top k (reverseRow a), (a.rank j - (k + cap n k)) := by
    symm
    apply sum_subset (subset_univ _)
    intro j _ hj
    rw [mem_top] at hj
    simp only [reverseRow, cap] at hj ⊢
    have := a.lt j
    split at hj
    · subst j
      simp [a.self]
    · omega
  rw [he, ← sum_add_distrib]
  apply sum_congr rfl
  intro j hj
  rw [mem_top] at hj
  simp only [reverseRow, cap] at hj ⊢
  split at hj <;> omega

/-- Twice the divisor, avoiding any convention about integer division. -/
theorem bound_formula (h : Valid n k) :
    bound n k * 2 =
      if 2*k < n then k * (2*n - 3*k - 1) else (n-k) * (n-k-1) := by
  have hp := h.pos
  have hr := h.room
  rw [bound, Nat.add_mul, sum_tail _ (by unfold cap; omega)]
  split
  · have e : n - (k + cap n k) = k + 1 := by unfold cap; omega
    have d : 2*n - 3*k - 1 = 2*cap n k + (k+1) := by unfold cap; omega
    rw [e, d, Nat.add_sub_cancel]
    ring
  · have z : cap n k = 0 := by unfold cap; omega
    simp [z]

theorem bound_pos (h : Valid n k) : 0 < bound n k := by
  have hp := h.pos
  have hr := h.room
  have eq := bound_formula h
  split at eq
  · have := Nat.mul_pos hp (show 0 < 2*n - 3*k - 1 by omega)
    omega
  · have := Nat.mul_pos (show 0 < n-k by omega) (show 0 < n-k-1 by omega)
    omega

/-- P1. A sharp row bound for every base ranking, in both k regimes. -/
theorem normalization (h : Valid n k) (a : Row i) :
    (∀ b, penalty k a b ≤ bound n k) ∧
    (∃ b, penalty k a b = bound n k) ∧
    0 < bound n k ∧
    bound n k * 2 =
      if 2*k < n then k * (2*n - 3*k - 1) else (n-k) * (n-k-1) :=
  ⟨penalty_le h a, ⟨reverseRow a, penalty_attained h a⟩, bound_pos h, bound_formula h⟩

end TNC
