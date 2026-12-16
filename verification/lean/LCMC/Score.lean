import TNC.Order
import Mathlib.Tactic.FieldSimp

/-! Adjusted neighborhood overlap. The full neighborhood is admissible. -/
namespace LCMC
open Finset TNC
variable {n k : ℕ} {i : Fin n}

structure Domain (n k : ℕ) : Prop where
  pos : 0 < k
  lt : k < n

abbrev Rows (n : ℕ) := (i : Fin n) → Row i

def byIndex {D : Type} [LinearOrder D] (X : Matrix n D) : Rows n :=
  fun i => ranks X i (Equiv.refl _)

def adjusted {α : Type} [DecidableEq α] (m k : ℕ) (A B : Finset α) : ℚ :=
  ((A ∩ B).card : ℚ) / k - (k : ℚ) / m

def localValue (k : ℕ) (a b : Row i) := adjusted (n - 1) k (top k a) (top k b)

def globalScore (k : ℕ) (X Y : Rows n) := mean fun i => localValue k (X i) (Y i)

/-- Natural subtraction gives max(0, 2k - m). -/
def lower (m k : ℕ) : ℚ := ((2 * k - m : ℕ) : ℚ) / k - (k : ℚ) / m
def upper (m k : ℕ) : ℚ := 1 - (k : ℚ) / m

theorem candidates (k : ℕ) (a : Row i) : top k a ⊆ univ.erase i := by
  intro j hj
  exact mem_erase.mpr ⟨by rintro rfl; simp [a.self] at hj, mem_univ _⟩

theorem top_size (h : Domain n k) (a : Row i) : (top k a).card = k := by
  by_cases hr : k + 1 < n
  · exact top_card ⟨h.pos, hr⟩ a
  have he : top k a = univ.erase i := by
    refine Subset.antisymm (candidates k a) ?_
    intro j hj
    have hj' := (mem_erase.mp hj).1
    have hz : a.rank j ≠ 0 := fun he => hj' (a.inj (he.trans a.self.symm))
    have := a.lt j
    rw [mem_top]
    omega
  rw [he, card_erase_of_mem (mem_univ i), card_univ, Fintype.card_fin]
  have := h.lt
  omega

/-- P2. The union fits inside the non-self candidate pool. -/
theorem local_bounds (h : Domain n k) (a b : Row i) :
    lower (n - 1) k ≤ localValue k a b ∧ localValue k a b ≤ upper (n - 1) k := by
  have hc := card_le_card (union_subset (candidates k a) (candidates k b))
  rw [card_erase_of_mem (mem_univ i), card_univ, Fintype.card_fin] at hc
  have hs := card_union_add_card_inter (top k a) (top k b)
  rw [top_size h, top_size h] at hs
  have hk : (0 : ℚ) < k := by exact_mod_cast h.pos
  unfold lower localValue adjusted upper
  constructor
  · rw [sub_le_sub_iff_right, div_le_div_iff_of_pos_right hk, Nat.cast_le]
    omega
  · rw [sub_le_sub_iff_right, div_le_iff₀ hk, one_mul, Nat.cast_le]
    exact (card_le_card inter_subset_left).trans (top_size h a).le

theorem bounds (h : Domain n k) (X Y : Rows n) :
    lower (n - 1) k ≤ globalScore k X Y ∧ globalScore k X Y ≤ upper (n - 1) k := by
  letI : Nonempty (Fin n) := ⟨⟨k, h.lt⟩⟩
  have rows := fun i => local_bounds h (X i) (Y i)
  exact ⟨(mean_const (α := Fin n) _).symm.le.trans (mean_le fun i => (rows i).1),
    (mean_le fun i => (rows i).2).trans (mean_const (α := Fin n) _).le⟩

theorem reverse_overlap (h : Domain n k) (a : Row i) :
    (top k a ∩ top k (reverseRow a)).card = 2 * k - (n - 1) := by
  have hn := h.lt
  have he : (top k a ∩ top k (reverseRow a)).image a.rank = Icc (n - k) k := by
    ext r
    rw [mem_image, mem_Icc]
    constructor
    · rintro ⟨j, hj, rfl⟩
      have hji := (mem_erase.mp (candidates k a (mem_inter.mp hj).1)).1
      simp only [mem_inter, mem_top, reverseRow, if_neg hji] at hj
      omega
    · intro hr
      have hm : r ∈ univ.image a.rank := by rw [a.image, mem_range]; omega
      obtain ⟨j, _, rfl⟩ := mem_image.mp hm
      have hji : j ≠ i := by rintro rfl; rw [a.self] at hr; omega
      refine ⟨j, ?_, rfl⟩
      simp only [mem_inter, mem_top, reverseRow, if_neg hji]
      omega
  rw [← card_image_of_injective _ a.inj, he, Nat.card_Icc]
  omega

/-- Both bounds are attained for every reference ranking, even when 2k > n-1. -/
theorem endpoints (h : Domain n k) (X : Rows n) :
    globalScore k X (fun i => reverseRow (X i)) = lower (n - 1) k ∧
    globalScore k X X = upper (n - 1) k := by
  letI : Nonempty (Fin n) := ⟨⟨k, h.lt⟩⟩
  have hk : (0 : ℚ) < k := by exact_mod_cast h.pos
  simp only [globalScore, localValue, adjusted, reverse_overlap h, inter_self, top_size h,
    div_self hk.ne', mean_const, lower, upper, and_self]

theorem universal_lower {m : ℕ} (hk : 0 < k) (hm : k ≤ m) : -(1 : ℚ) / 2 ≤ lower m k := by
  have hk' : (0 : ℚ) < k := by exact_mod_cast hk
  have hm' : (k : ℚ) ≤ m := by exact_mod_cast hm
  have hp := hk'.trans_le hm'
  unfold lower
  by_cases hs : 2 * k ≤ m
  · rw [Nat.sub_eq_zero_of_le hs, Nat.cast_zero, zero_div]
    have hs' : (2 : ℚ) * k ≤ m := by exact_mod_cast hs
    field_simp
    linarith
  · rw [Nat.cast_sub (by omega : m ≤ 2 * k)]
    push_cast
    have hs' : (m : ℚ) ≤ 2 * k := by exact_mod_cast (by omega : m ≤ 2 * k)
    field_simp
    nlinarith [mul_nonneg (sub_nonneg.mpr hs') (show (0 : ℚ) ≤ 2 * m - k by linarith)]

theorem floor_bound (h : Domain n k) (X Y : Rows n) : -(1 : ℚ) / 2 ≤ globalScore k X Y :=
  (universal_lower h.pos (Nat.le_sub_one_of_lt h.lt)).trans (bounds h X Y).1

theorem full (hn : 1 < n) (X Y : Rows n) : globalScore (n - 1) X Y = 0 := by
  have h : Domain n (n - 1) := ⟨by omega, by omega⟩
  have hp : (0 : ℚ) < ↑(n - 1) := by exact_mod_cast h.pos
  have hb := bounds h X Y
  rw [lower, upper, show 2 * (n - 1) - (n - 1) = n - 1 by omega, div_self hp.ne',
    sub_self] at hb
  exact le_antisymm hb.2 hb.1

/-- P3. Equality of sets, without requiring equality of ranks. -/
theorem local_max_iff (h : Domain n k) (a b : Row i) :
    localValue k a b = upper (n - 1) k ↔ top k a = top k b := by
  have hk : (0 : ℚ) < k := by exact_mod_cast h.pos
  rw [localValue, adjusted, upper, sub_left_inj, div_eq_iff hk.ne', one_mul, Nat.cast_inj]
  constructor
  · intro he
    have ha := eq_of_subset_of_card_le inter_subset_left
      (show (top k a).card ≤ (top k a ∩ top k b).card by rw [top_size h, he])
    have hb := eq_of_subset_of_card_le inter_subset_right
      (show (top k b).card ≤ (top k a ∩ top k b).card by rw [top_size h, he])
    exact ha.symm.trans hb
  · intro he
    rw [he, inter_self, top_size h]

theorem max_iff (h : Domain n k) (X Y : Rows n) :
    globalScore k X Y = upper (n - 1) k ↔ ∀ i, top k (X i) = top k (Y i) := by
  letI : Nonempty (Fin n) := ⟨⟨k, h.lt⟩⟩
  have hn : (0 : ℚ) < Fintype.card (Fin n) := by positivity
  have he : globalScore k X Y = upper (n - 1) k ↔
      globalScore k X Y = mean (fun _ : Fin n => upper (n - 1) k) := by rw [mean_const]
  rw [he, globalScore, mean, mean, div_left_inj' hn.ne',
    sum_eq_sum_iff_of_le (fun i _ => (local_bounds h (X i) (Y i)).2)]
  simp [local_max_iff h]

/-- P4. Swapping the spaces or changing ranks without crossing the cutoff. -/
theorem symmetry (k : ℕ) (X Y : Rows n) : globalScore k X Y = globalScore k Y X := by
  unfold globalScore localValue adjusted
  simp only [inter_comm]

theorem membership_invariance {X Y X' Y' : Rows n}
    (hx : ∀ i, top k (X i) = top k (X' i)) (hy : ∀ i, top k (Y i) = top k (Y' i)) :
    globalScore k X Y = globalScore k X' Y' := by
  simp only [globalScore, localValue, hx, hy]

end LCMC
