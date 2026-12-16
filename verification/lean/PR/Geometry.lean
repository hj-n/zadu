import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Fin.VecNotation
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Six aligned observations on the line. Distances are absolute differences. -/
namespace PR
abbrev Id := Fin 6
abbrev Layout := Id → ℝ
abbrev Lengths := Fin 15 → ℝ

def X {R : Type} [Ring R] (L : R) : Id → R := ![0,1,3,L,L+1,L+3]
def Y {R : Type} [Ring R] (L : R) : Id → R := ![0,3,1,L,L+3,L+1]
def nx : Id → Id := ![1,0,1,4,3,4]
def ny : Id → Id := ![2,2,0,5,5,3]

def edge : Fin 15 → Id × Id :=
  ![(0,1),(0,2),(0,3),(0,4),(0,5),(1,2),(1,3),(1,4),(1,5),
    (2,3),(2,4),(2,5),(3,4),(3,5),(4,5)]

theorem upper_triangle :
    (∀ k, (edge k).1 < (edge k).2) ∧
    ∀ i j : Id, i < j → ∃! k, edge k = (i,j) := by
  simp only [ExistsUnique]
  decide +kernel

noncomputable def lengths (z : Layout) : Lengths :=
  fun k => |z (edge k).1 - z (edge k).2|

def u (L : ℝ) : Lengths :=
  ![1,3,L,L+1,L+3,2,L-1,L,L+2,L-3,L-2,L,1,3,2]
def v (L : ℝ) : Lengths :=
  ![3,1,L,L+3,L+1,2,L-3,L,L-2,L-1,L+2,L,3,1,2]

set_option maxHeartbeats 2400000
set_option maxRecDepth 8192

theorem pair_lengths {L : ℝ} (h : 5 < L) :
    lengths (X L) = u L ∧ lengths (Y L) = v L := by
  constructor <;> apply funext
  all_goals
    simp +decide [Fin.forall_fin_succ, lengths, edge, X, Y, u, v, Matrix.cons_val, abs_eq_max_neg]
    repeat' first | apply And.intro | rw [max_eq_left (by linarith)] | rw [max_eq_right (by linarith)] | linarith

def UniqueNearest (z : Layout) (f : Id → Id) : Prop :=
  ∀ i, f i ≠ i ∧ ∀ j, j ≠ i → j ≠ f i → |z i - z (f i)| < |z i - z j|

theorem unique_nearest {L : ℝ} (h : 5 < L) :
    UniqueNearest (X L) nx ∧ UniqueNearest (Y L) ny := by
  simp +decide [UniqueNearest, Fin.forall_fin_succ, nx, ny, X, Y, Matrix.cons_val,
    abs_eq_max_neg]
  repeat' apply And.intro
  all_goals
    first
    | linarith
    | (left; linarith)
    | (right; linarith)
    | (left; constructor <;> linarith)
    | (right; constructor <;> linarith)

theorem changed : ∀ i, nx i ≠ ny i := by decide +kernel

end PR
