import CATNC.Score

namespace CATNC
open Finset TNC
variable {n k : ℕ} {i : Fin n} {C : Type} [DecidableEq C]
variable {α : Type} [Fintype α] [Nonempty α]

def favorable (k : ℕ) (L : Fin n → C) (a b : Row i) :=
  (∀ j ∈ top k b \ top k a, L j = L i) ∧ (∀ j ∈ top k a \ top k b, L j ≠ L i)

private theorem quality_one (same : Bool) (h : Valid n k) (L : Fin n → C) (a b : Row i) :
    quality same k L a b = 1 ↔ ∀ j ∈ top k b \ top k a, decide (L j = L i) ≠ same := by
  rw [quality, sub_eq_self, div_eq_zero_iff, Nat.cast_eq_zero, Nat.cast_eq_zero,
    or_iff_left (bound_pos h).ne', charge, sum_eq_zero_iff_of_nonneg (fun _ _ => Nat.zero_le _)]
  constructor
  · intro hz j hj he
    obtain ⟨hb, ha⟩ := mem_sdiff.mp hj
    have hu := hz j (mem_filter.mpr ⟨hb, he⟩)
    have hji := (mem_erase.mp (LCMC.candidates k b hb)).1
    have hp : a.rank j ≠ 0 := fun e => hji (a.inj (e.trans a.self.symm))
    exact ha ((mem_top a j).mpr (by omega))
  · intro hn j hj
    obtain ⟨hb, he⟩ := mem_filter.mp hj
    have ha : j ∈ top k a := by
      by_contra hm
      exact hn j (mem_sdiff.mpr ⟨hb, hm⟩) he
    exact Nat.sub_eq_zero_of_le ((mem_top a j).mp ha).2

/-- P2. Under averaging, every anchor and every priority must pass both tests. -/
theorem perfect_iff (h : Valid n k) (L : Fin n → C) (X Y : Rankings n α) :
    caT k L X Y = 1 ∧ caC k L X Y = 1 ↔
      ∀ i p, favorable k L (X i p) (Y i p) := by
  letI : Nonempty (Fin n) := ⟨⟨k, by have := h.room; omega⟩⟩
  rw [caT, caC, filtered, filtered, avg_perfect (fun i p => quality_le false k L (X i p) (Y i p)),
    avg_perfect (fun i p => quality_le true k L (Y i p) (X i p))]
  simp [quality_one _ h, favorable, forall_and]

def overlap (k : ℕ) (a b : Row i) : ℚ := ((top k a ∩ top k b).card : ℚ) / k

def nh (k : ℕ) (L : Fin n → C) (X : Rankings n α) :=
  average fun i p => NH.fraction k L (X i p)

def qnx (k : ℕ) (X Y : Rankings n α) :=
  average fun i p => overlap k (X i p) (Y i p)

/-- The new hits are contained in the disjoint union of old hits and gains.
Equality means all gains match and no old hit was lost. -/
private theorem hit_count (k : ℕ) (L : Fin n → C) (a b : Row i) :
    (NH.hits k L b).card ≤ (top k b \ top k a).card + (NH.hits k L a).card ∧
    ((NH.hits k L b).card = (top k b \ top k a).card + (NH.hits k L a).card ↔
      favorable k L a b) := by
  let g := top k b \ top k a
  have hd : Disjoint g (NH.hits k L a) :=
    disjoint_left.mpr fun _ hj hm => (mem_sdiff.mp hj).2 (mem_filter.mp hm).1
  have hs : NH.hits k L b ⊆ g ∪ NH.hits k L a := by
    intro j hj
    obtain ⟨hb, he⟩ := mem_filter.mp hj
    by_cases ha : j ∈ top k a
    · exact mem_union_right _ (mem_filter.mpr ⟨ha, he⟩)
    · exact mem_union_left _ (mem_sdiff.mpr ⟨hb, ha⟩)
  rw [← card_union_of_disjoint hd]
  refine ⟨card_le_card hs, ?_⟩
  constructor
  · intro hc
    have he := eq_of_subset_of_card_le hs hc.ge
    constructor
    · intro j hj
      have hm : j ∈ NH.hits k L b := he.symm ▸ (mem_union_left (NH.hits k L a) hj)
      exact (mem_filter.mp hm).2
    · intro j hj hl
      obtain ⟨ha, hb⟩ := mem_sdiff.mp hj
      have hm : j ∈ NH.hits k L b := by rw [he]; exact mem_union_right _ (mem_filter.mpr ⟨ha, hl⟩)
      exact hb (mem_filter.mp hm).1
  · intro hf
    apply congrArg Finset.card
    apply Subset.antisymm hs
    intro j hj
    rcases mem_union.mp hj with hg | hm
    · exact mem_filter.mpr ⟨(mem_sdiff.mp hg).1, hf.1 j hg⟩
    · obtain ⟨ha, he⟩ := mem_filter.mp hm
      refine mem_filter.mpr ⟨?_, he⟩
      by_contra hb
      exact hf.2 j (mem_sdiff.mpr ⟨ha, hb⟩) he

private theorem hit_gain (h : Valid n k) (L : Fin n → C) (a b : Row i) :
    let v := NH.fraction k L b - NH.fraction k L a + overlap k a b
    v ≤ 1 ∧ (v = 1 ↔ favorable k L a b) := by
  have hk : (0 : ℚ) < k := by exact_mod_cast h.pos
  have ht := card_sdiff_add_card_inter (top k b) (top k a)
  rw [inter_comm, top_card h] at ht
  have hs : ((top k b \ top k a).card : ℚ) + (top k a ∩ top k b).card = k := by exact_mod_cast ht
  obtain ⟨hu, he⟩ := hit_count k L a b
  have hp : ((NH.hits k L b).card : ℚ) ≤
      (top k b \ top k a).card + ((NH.hits k L a).card : ℚ) := by exact_mod_cast hu
  dsimp only [NH.fraction, overlap]
  rw [← sub_div, ← add_div, div_le_iff₀ hk, div_eq_iff hk.ne', one_mul]
  refine ⟨by linarith, ?_⟩
  rw [← he, ← Nat.cast_inj (R := ℚ), Nat.cast_add]
  constructor <;> intro hx <;> linarith

theorem nh_gain (h : Valid n k) (L : Fin n → C) (X Y : Rankings n α) :
    nh k L Y - nh k L X ≤ 1 - qnx k X Y ∧
    (caT k L X Y = 1 ∧ caC k L X Y = 1 ↔ nh k L Y - nh k L X = 1 - qnx k X Y) := by
  letI : Nonempty (Fin n) := ⟨⟨k, by have := h.room; omega⟩⟩
  let f := fun i p => NH.fraction k L (Y i p) - NH.fraction k L (X i p) + overlap k (X i p) (Y i p)
  have hu : ∀ i p, f i p ≤ 1 := fun i p => (hit_gain h L (X i p) (Y i p)).1
  have hm : average f ≤ 1 := by
    refine (mean_le ?_).trans (mean_const (α := Fin n) 1).le
    intro i
    exact (mean_le (hu i)).trans (mean_const (α := α) 1).le
  have hv : average f = nh k L Y - nh k L X + qnx k X Y := by
    unfold f
    rw [avg_add, avg_sub]
    rfl
  rw [le_sub_iff_add_le, eq_sub_iff_add_eq, ← hv, perfect_iff h, avg_perfect hu]
  exact ⟨hm, forall_congr' fun i => forall_congr' fun p => (hit_gain h L (X i p) (Y i p)).2.symm⟩

/-- Express raw overlap using the already formalized LCMC correction. -/
theorem qnx_lcmc (h : Valid n k) (X Y : Rankings n α) :
    qnx k X Y = average (fun i p => LCMC.localValue k (X i p) (Y i p)) + (k : ℚ) / ↑(n - 1 : ℕ) := by
  letI : Nonempty (Fin n) := ⟨⟨k, by have := h.room; omega⟩⟩
  unfold LCMC.localValue LCMC.adjusted
  rw [avg_sub]
  have hc : average (fun (_ : Fin n) (_ : α) => (k : ℚ) / ↑(n - 1 : ℕ)) = (k : ℚ) / ↑(n - 1 : ℕ) := by
    simp only [average, mean_const]
  rw [hc, sub_add_cancel]
  rfl

end CATNC
