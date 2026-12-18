import ND.Score
import TNC.Ties

/-! A geometric counterexample, computed from one-dimensional integer coordinates. -/
namespace ND
open TNC
open LCMC (byIndex)

def x : Fin 4 → ℤ := ![0, 1, 7, 9]
def y : Fin 4 → ℤ := ![0, 7, 1, 9]

def distances (z : Fin 4 → ℤ) : Matrix 4 ℤ := fun i j => (z i - z j) ^ 2

def X := byIndex (distances x)
def Y := byIndex (distances y)

set_option maxHeartbeats 4000000 in
set_option maxRecDepth 8192 in
theorem no_ties : NoTies (distances x) ∧ NoTies (distances y) := by
  unfold NoTies
  decide +kernel

set_option maxHeartbeats 4000000 in
set_option maxRecDepth 8192 in
private theorem pairings (mode : Mode) :
    (∀ i, neighbors mode 1 X i = {(![1, 0, 3, 2] : Fin 4 → Fin 4) i}) ∧
    (∀ i, neighbors mode 1 Y i = {(![2, 3, 0, 1] : Fin 4 → Fin 4) i}) := by
  cases mode <;> decide +kernel

/-- All four nearest neighbors change, yet the score is zero in both modes. -/
theorem counterexample (mode : Mode) :
    (∀ i, neighbors mode 1 X i ≠ neighbors mode 1 Y i) ∧ score mode 1 X Y = 0 := by
  obtain ⟨hx, hy⟩ := pairings mode
  constructor
  · simp only [hx, hy]
    decide +kernel
  · apply (zero_iff_counts mode (show LCMC.Domain 4 1 from ⟨by decide, by decide⟩) X Y).mpr
    funext i j
    simp only [counts, hx, hy]
    revert i j
    decide +kernel

end ND
