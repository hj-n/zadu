import NH.Score

/-! Class-aware trustworthiness and continuity on the same ranks as ordinary T&C. -/
namespace CATNC
open Finset TNC
variable {n k : ℕ} {i : Fin n} {C : Type} [DecidableEq C]
variable {α : Type} [Fintype α]

/-- Filter only after computing the top-k set over all classes. Shared IDs
contribute zero through truncated rank subtraction, just as in TNC.penalty. -/
def charge (same : Bool) (k : ℕ) (L : Fin n → C) (a b : Row i) :=
  ∑ j ∈ top k b with decide (L j = L i) = same, (a.rank j - k)

def quality (same : Bool) (k : ℕ) (L : Fin n → C) (a b : Row i) : ℚ :=
  1 - (charge same k L a b : ℚ) / bound n k

def average (f : Fin n → α → ℚ) := mean fun i => mean (f i)

def filtered (same : Bool) (k : ℕ) (L : Fin n → C) (X Y : Rankings n α) :=
  average fun i p => quality same k L (X i p) (Y i p)

def caT (k : ℕ) (L : Fin n → C) (X Y : Rankings n α) := filtered false k L X Y
def caC (k : ℕ) (L : Fin n → C) (X Y : Rankings n α) := filtered true k L Y X

theorem split_penalty (k : ℕ) (L : Fin n → C) (a b : Row i) :
    charge false k L a b + charge true k L a b = penalty k a b := by
  rw [add_comm]
  simpa only [charge, penalty, decide_eq_true_eq, decide_eq_false_iff_not] using
    sum_filter_add_sum_filter_not (top k b) (fun j => L j = L i) (fun j => a.rank j - k)

theorem split_row (k : ℕ) (L : Fin n → C) (a b : Row i) :
    localScore k a b = quality false k L a b + quality true k L a b - 1 := by
  unfold localScore quality
  rw [← split_penalty k L, Nat.cast_add, add_div]
  ring

theorem avg_add (f g : Fin n → α → ℚ) :
    average (fun i p => f i p + g i p) = average f + average g := by
  simp only [average, mean, sum_add_distrib, add_div]

theorem avg_sub (f g : Fin n → α → ℚ) :
    average (fun i p => f i p - g i p) = average f - average g := by
  simp only [average, mean, sum_sub_distrib, sub_div]

variable [Nonempty α]

theorem avg_perfect [Nonempty (Fin n)] {f : Fin n → α → ℚ} (h : ∀ i p, f i p ≤ 1) :
    average f = 1 ↔ ∀ i p, f i p = 1 := by
  have hu (i : Fin n) : mean (f i) ≤ 1 :=
    (mean_le (h i)).trans (mean_const (α := α) 1).le
  rw [average, mean_perfect hu]
  exact forall_congr' fun i => mean_perfect (h i)

private theorem split_score (h : Valid n k) (L : Fin n → C) (X Y : Rankings n α) :
    score k X Y = caT k L X Y + caC k L Y X - 1 := by
  letI : Nonempty (Fin n) := ⟨⟨k, by have := h.room; omega⟩⟩
  change average (fun i p => localScore k (X i p) (Y i p)) = _
  simp_rw [split_row k L]
  rw [avg_sub, avg_add]
  have hc : average (fun (_ : Fin n) (_ : α) => (1 : ℚ)) = 1 := by
    simp only [average, mean_const]
  rw [hc]
  rfl

/-- P1. The complementary term comes from the opposite orientation. -/
theorem decomposition (h : Valid n k) (L : Fin n → C) (X Y : Rankings n α) :
    score k X Y = caT k L X Y + caC k L Y X - 1 ∧
    score k Y X = caC k L X Y + caT k L Y X - 1 :=
  ⟨split_score h L X Y, by rw [add_comm, split_score h L Y X]⟩

theorem quality_le (same : Bool) (k : ℕ) (L : Fin n → C) (a b : Row i) :
    quality same k L a b ≤ 1 :=
  sub_le_self _ (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))

private theorem filtered_le (h : Valid n k) (same : Bool) (L : Fin n → C)
    (X Y : Rankings n α) : filtered same k L X Y ≤ 1 := by
  letI : Nonempty (Fin n) := ⟨⟨k, by have := h.room; omega⟩⟩
  refine (mean_le ?_).trans (mean_const (α := Fin n) 1).le
  intro i
  exact (mean_le (fun p => quality_le same k L (X i p) (Y i p))).trans
    (mean_const (α := α) 1).le

theorem dominance (h : Valid n k) (L : Fin n → C) (X Y : Rankings n α) :
    (score k X Y ≤ caT k L X Y ∧ caT k L X Y ≤ 1) ∧
    (score k Y X ≤ caC k L X Y ∧ caC k L X Y ≤ 1) := by
  obtain ⟨ht, hc⟩ := decomposition h L X Y
  have ht' : caT k L Y X ≤ 1 := filtered_le h false L Y X
  have hc' : caC k L Y X ≤ 1 := filtered_le h true L X Y
  exact ⟨⟨by linarith, filtered_le h false L X Y⟩, ⟨by linarith, filtered_le h true L Y X⟩⟩

end CATNC
