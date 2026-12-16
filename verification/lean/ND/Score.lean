import LCMC.Score
import Mathlib.Data.Real.Sqrt

/-! Neighbor Dissimilarity, with both graph conventions and a zero diagonal. -/
namespace ND
open Finset TNC
open LCMC (Rows Domain)
variable {n k : ℕ}

inductive Mode where
  | directed
  | undirected

/-- All edges have weight one. The undirected graph is the union with its transpose. -/
def neighbors (mode : Mode) (k : ℕ) (X : Rows n) (i : Fin n) : Finset (Fin n) :=
  match mode with
  | .directed => top k (X i)
  | .undirected => top k (X i) ∪ univ.filter (fun j => i ∈ top k (X j))

def counts (mode : Mode) (k : ℕ) (X : Rows n) : Matrix n ℕ :=
  fun i j => if i = j then 0 else
    (neighbors mode k X i ∩ neighbors mode k X j).card

def similarity (mode : Mode) (k : ℕ) (X : Rows n) : Matrix n ℚ :=
  fun i j => (counts mode k X i j : ℚ) / k

/-- Squared Frobenius norm of the positive part. Reversing the arguments
gives the squared norm of the negative part of the same difference. -/
def energy (S T : Matrix n ℚ) : ℚ :=
  ∑ i, ∑ j, (max (S i j - T i j) 0) ^ 2

def squared (S T : Matrix n ℚ) := max (energy S T) (energy T S)

noncomputable def score (mode : Mode) (k : ℕ) (X Y : Rows n) : ℝ :=
  Real.sqrt (squared (similarity mode k X) (similarity mode k Y) : ℝ)

private theorem energy_nonneg (S T : Matrix n ℚ) : 0 ≤ energy S T :=
  sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _

private theorem energy_zero (S T : Matrix n ℚ) :
    energy S T = 0 ↔ ∀ i j, S i j ≤ T i j := by
  unfold energy
  rw [sum_eq_zero_iff_of_nonneg (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _)]
  simp only [mem_univ, forall_const, sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _),
    sq_eq_zero_iff, max_eq_right_iff, sub_nonpos]

private theorem root_zero (S T : Matrix n ℚ) : Real.sqrt (squared S T : ℝ) = 0 ↔ S = T := by
  have hp := energy_nonneg S T
  have hm := energy_nonneg T S
  have hs : 0 ≤ squared S T := hp.trans (le_max_left _ _)
  rw [Real.sqrt_eq_zero (by exact_mod_cast hs), Rat.cast_eq_zero]
  constructor
  · intro h
    have le := max_le_iff.mp (show max (energy S T) (energy T S) ≤ 0 from h.le)
    funext i j
    exact le_antisymm ((energy_zero S T).mp (le_antisymm le.1 hp) i j)
      ((energy_zero T S).mp (le_antisymm le.2 hm) i j)
  · rintro rfl
    rw [squared, max_self, energy_zero]
    exact fun _ _ => le_rfl

/-- P3. Zero characterizes the normalized, diagonal-cleared matrices. -/
theorem zero_iff (mode : Mode) (k : ℕ) (X Y : Rows n) :
    score mode k X Y = 0 ↔ similarity mode k X = similarity mode k Y :=
  root_zero _ _

/-- With a common positive k the same test can use exact integer counts. -/
theorem zero_iff_counts (mode : Mode) (h : Domain n k) (X Y : Rows n) :
    score mode k X Y = 0 ↔ counts mode k X = counts mode k Y := by
  have hk : (0 : ℚ) < k := by exact_mod_cast h.pos
  rw [zero_iff]
  constructor
  · intro he
    funext i j
    have e := congrFun (congrFun he i) j
    rwa [similarity, similarity, div_left_inj' hk.ne', Nat.cast_inj] at e
  · intro he
    unfold similarity
    rw [he]

end ND
