import TNC.Rank

namespace TNC
open Finset
variable {n k : ℕ} {i : Fin n} {α : Type} [Fintype α]

def mean (f : α → ℚ) : ℚ := (∑ j, f j) / Fintype.card α

theorem mean_const [Nonempty α] (c : ℚ) : mean (fun _ : α => c) = c := by
  have hn : (0 : ℚ) < Fintype.card α := by exact_mod_cast Fintype.card_pos
  rw [mean, sum_const, card_univ, nsmul_eq_mul, mul_comm, mul_div_cancel_right₀ _ hn.ne']

theorem mean_le [Nonempty α] {f g : α → ℚ} (h : ∀ j, f j ≤ g j) :
    mean f ≤ mean g := by
  apply div_le_div_of_nonneg_right (sum_le_sum (fun j _ => h j))
  positivity

theorem mean_bounds [Nonempty α] {f : α → ℚ} (h : ∀ j, 0 ≤ f j ∧ f j ≤ 1) :
    0 ≤ mean f ∧ mean f ≤ 1 := by
  constructor
  · exact (mean_const (α := α) 0).symm.le.trans (mean_le fun j => (h j).1)
  · exact (mean_le fun j => (h j).2).trans (mean_const (α := α) 1).le

theorem mean_perfect [Nonempty α] {f : α → ℚ} (h : ∀ j, f j ≤ 1) :
    mean f = 1 ↔ ∀ j, f j = 1 := by
  have hn : (0 : ℚ) < Fintype.card α := by exact_mod_cast Fintype.card_pos
  have he : mean f = 1 ↔ mean f = mean (fun _ : α => 1) := by rw [mean_const]
  rw [he, mean, mean, div_left_inj' hn.ne', sum_eq_sum_iff_of_le (fun j _ => h j)]
  simp

def localScore (k : ℕ) (a b : Row i) : ℚ :=
  1 - (penalty k a b : ℚ) / bound n k

theorem local_bounds (h : Valid n k) (a b : Row i) :
    0 ≤ localScore k a b ∧ localScore k a b ≤ 1 := by
  have hb : (0 : ℚ) < bound n k := by exact_mod_cast bound_pos h
  have hp : (penalty k a b : ℚ) ≤ bound n k := by exact_mod_cast penalty_le h a b
  unfold localScore
  have hu := div_le_div_of_nonneg_right hp hb.le
  rw [div_self hb.ne'] at hu
  exact ⟨sub_nonneg.mpr hu, sub_le_self _ (div_nonneg (Nat.cast_nonneg _) hb.le)⟩

theorem local_perfect (h : Valid n k) (a b : Row i) :
    localScore k a b = 1 ↔ top k a = top k b := by
  rw [localScore, sub_eq_self, div_eq_zero_iff, ← penalty_zero h]
  simp [Nat.ne_of_gt (bound_pos h)]

/-- Use a singleton for a fixed ranking or the whole permutation space for ties. -/
abbrev Rankings (n : ℕ) (α : Type) := (i : Fin n) → α → Row i

def rowMean (k : ℕ) (X Y : Rankings n α) (i : Fin n) : ℚ :=
  mean fun p => localScore k (X i p) (Y i p)

def score (k : ℕ) (X Y : Rankings n α) : ℚ := mean (rowMean k X Y)

def pair (k : ℕ) (X Y : Rankings n α) : ℚ × ℚ := (score k X Y, score k Y X)

/-- P2. The same quantification covers both directions by swapping X and Y. -/
theorem boundedness [Nonempty α] (h : Valid n k) (X Y : Rankings n α) :
    (∀ i, 0 ≤ rowMean k X Y i ∧ rowMean k X Y i ≤ 1) ∧
    (0 ≤ score k X Y ∧ score k X Y ≤ 1) := by
  have hn := h.room
  letI : Nonempty (Fin n) := ⟨⟨0, by omega⟩⟩
  have rows : ∀ i, 0 ≤ rowMean k X Y i ∧ rowMean k X Y i ≤ 1 :=
    fun i => mean_bounds fun p => local_bounds h (X i p) (Y i p)
  exact ⟨rows, mean_bounds rows⟩

/-- P3. A perfect mean requires agreement at every anchor and every priority. -/
theorem perfect [Nonempty α] (h : Valid n k) (X Y : Rankings n α) :
    score k X Y = 1 ↔ ∀ i p, top k (X i p) = top k (Y i p) := by
  have hn := h.room
  letI : Nonempty (Fin n) := ⟨⟨0, by omega⟩⟩
  rw [score, mean_perfect (fun i => ((boundedness h X Y).1 i).2)]
  apply forall_congr'
  intro i
  rw [rowMean, mean_perfect (fun p => (local_bounds h (X i p) (Y i p)).2)]
  exact forall_congr' fun p => local_perfect h (X i p) (Y i p)

theorem perfect_both [Nonempty α] (h : Valid n k) (X Y : Rankings n α) :
    score k X Y = 1 ↔ score k Y X = 1 := by
  rw [perfect h, perfect h]
  exact ⟨fun e i p => (e i p).symm, fun e i p => (e i p).symm⟩

/-- P4. Continuity uses the reverse rank comparison. -/
theorem duality (k : ℕ) (X Y : Rankings n α) :
    pair k Y X = (pair k X Y).swap := rfl

end TNC
