import CATNC.Perfect
import TNC.Ties

/-! A tie-free rectangle with the middle two row IDs exchanged in the projection. -/
namespace CATNC
open TNC

def original : Fin 4 → ℤ × ℤ := fun i => #[(0, 0), (1, 0), (1, 2), (0, 2)][i.val]!
def projection : Fin 4 → ℤ × ℤ := fun i => #[(0, 0), (1, 2), (1, 0), (0, 2)][i.val]!
def labels : Fin 4 → ℕ := fun i => #[0, 1, 0, 1][i.val]!

def distances (z : Fin 4 → ℤ × ℤ) : Matrix 4 ℤ := fun i j =>
  ((z i).1 - (z j).1) ^ 2 + ((z i).2 - (z j).2) ^ 2

set_option maxHeartbeats 4000000 in
set_option maxRecDepth 8192 in
theorem no_ties : NoTies (distances original) ∧ NoTies (distances projection) := by
  unfold NoTies
  decide +kernel

set_option maxHeartbeats 8000000 in
set_option maxRecDepth 8192 in
private theorem rectangle_rows : ∀ i : Fin 4,
    let a := LCMC.byIndex (distances original) i
    let b := LCMC.byIndex (distances projection) i
    localScore 1 a b = 0 ∧ localScore 1 b a = 0 ∧
    quality false 1 labels a b = 1 ∧ quality true 1 labels b a = 1 ∧
    NH.fraction 1 labels a = 0 ∧ NH.fraction 1 labels b = 1 ∧ overlap 1 a b = 0 := by
  decide +kernel

/-- The example works under every nonempty finite priority policy, including
a single index order and uniform averaging over all permutations. -/
theorem counterexample {α : Type} [Fintype α] [Nonempty α] (policy : α → Priority 4) :
    let X := resolve (distances original) policy
    let Y := resolve (distances projection) policy
    pair 1 X Y = (0, 0) ∧ caT 1 labels X Y = 1 ∧ caC 1 labels X Y = 1 ∧
    caT 1 labels Y X = 0 ∧ caC 1 labels Y X = 0 ∧
    nh 1 labels X = 0 ∧ nh 1 labels Y = 1 ∧ qnx 1 X Y = 0 := by
  let X := resolve (distances original) policy
  let Y := resolve (distances projection) policy
  have hx (i : Fin 4) (p : α) : X i p = LCMC.byIndex (distances original) i :=
    priority_independent no_ties.1 i _ _
  have hy (i : Fin 4) (p : α) : Y i p = LCMC.byIndex (distances projection) i :=
    priority_independent no_ties.2 i _ _
  have h₁ := fun i => (rectangle_rows i).1
  have h₂ := fun i => (rectangle_rows i).2.1
  have h₃ := fun i => (rectangle_rows i).2.2.1
  have h₄ := fun i => (rectangle_rows i).2.2.2.1
  have h₅ := fun i => (rectangle_rows i).2.2.2.2.1
  have h₆ := fun i => (rectangle_rows i).2.2.2.2.2.1
  have h₇ := fun i => (rectangle_rows i).2.2.2.2.2.2
  have ht : score 1 X Y = 0 := by
    unfold score rowMean
    simp only [hx, hy, h₁, mean_const]
  have hc : score 1 Y X = 0 := by
    unfold score rowMean
    simp only [hx, hy, h₂, mean_const]
  have hat : caT 1 labels X Y = 1 := by simp only [caT, filtered, average, hx, hy, h₃, mean_const]
  have hac : caC 1 labels X Y = 1 := by simp only [caC, filtered, average, hx, hy, h₄, mean_const]
  obtain ⟨ft, fc⟩ := decomposition (show Valid 4 1 from ⟨by decide, by decide⟩) labels X Y
  have rt : caT 1 labels Y X = 0 := by linarith
  have rc : caC 1 labels Y X = 0 := by linarith
  refine ⟨Prod.ext ht hc, hat, hac, rt, rc, ?_⟩
  change nh 1 labels X = 0 ∧ nh 1 labels Y = 1 ∧ qnx 1 X Y = 0
  simp only [nh, qnx, average, hx, hy, h₅, h₆, h₇, mean_const, and_self]

end CATNC
