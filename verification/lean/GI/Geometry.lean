import GI.Range
import Mathlib.Data.Fin.VecNotation
import Mathlib.Algebra.BigOperators.Fin

namespace GI

abbrev Point (R : Type) := R × R

structure Quad (R : Type) where
  a : Point R
  b : Point R
  c : Point R
  d : Point R

inductive Diagonal | ac | bd
  deriving DecidableEq

open Diagonal

section Coordinates
variable {R : Type} [CommRing R]

def kite (t h c : R) : Quad R := ⟨(0,0), (t,h), (c,0), (t,-h)⟩

def turn (a b c : Point R) :=
  (b.1 - a.1) * (c.2 - a.2) - (b.2 - a.2) * (c.1 - a.1)

def distSq (a b : Point R) := (a.1 - b.1)^2 + (a.2 - b.2)^2

/-- Translated in-circle determinant. For clockwise triangles a positive
value means the remaining vertex is strictly outside the circumcircle. -/
def inc (a b c d : Point R) :=
  distSq a d * turn d b c - distSq b d * turn d a c + distSq c d * turn d a b

def turns (x : Quad R) :=
  (turn x.a x.b x.c, turn x.a x.c x.d, turn x.a x.b x.d, turn x.b x.c x.d)

def tests (x : Quad R) :=
  (inc x.a x.b x.c x.d, inc x.a x.c x.d x.b, inc x.a x.b x.d x.c, inc x.b x.c x.d x.a)

theorem kite_turns (t h c : R) :
    turns (kite t h c) = (-(h*c), -(h*c), -(2*h*t), -(2*h*(c-t))) := by
  simp only [turns, turn, kite, Prod.mk.injEq]
  exact ⟨by ring, by ring, by ring, by ring⟩

def testValue (t h c : R) := 2*h*c*(t^2+h^2-c*t)

theorem kite_tests (t h c : R) :
    tests (kite t h c) =
      (testValue t h c, testValue t h c, -testValue t h c, -testValue t h c) := by
  simp only [tests, kite, inc, distSq, turn, testValue, Prod.mk.injEq]
  exact ⟨by ring, by ring, by ring, by ring⟩

end Coordinates

noncomputable section

def clockwise (x : Quad ℝ) :=
  let (a,b,c,d) := turns x
  a < 0 ∧ b < 0 ∧ c < 0 ∧ d < 0

/-- All four triples are tested. Two have strictly empty circumcircles,
and the remaining two strictly contain the fourth point. -/
def delaunay (x : Quad ℝ) (e : Diagonal) :=
  clockwise x ∧
  let (a,b,c,d) := tests x
  match e with
  | ac => 0 < a ∧ 0 < b ∧ c < 0 ∧ d < 0
  | bd => a < 0 ∧ b < 0 ∧ 0 < c ∧ 0 < d

theorem unique {x : Quad ℝ} {e : Diagonal} (he : delaunay x e) :
    ∀ d, delaunay x d ↔ d = e := by
  intro d
  constructor
  · intro hd
    cases e <;> cases d <;> simp only [delaunay] at he hd <;>
      first | rfl | exact False.elim (lt_asymm he.2.1 hd.2.1)
  · rintro rfl
    exact he

theorem convex {t h c : ℝ} (ht : 0 < t) (hh : 0 < h) (hc : t < c) :
    clockwise (kite t h c) := by
  have hp := ht.trans hc
  have hs := sub_pos.mpr hc
  rw [clockwise, kite_turns]
  exact ⟨neg_neg_of_pos (by positivity), neg_neg_of_pos (by positivity),
    neg_neg_of_pos (by positivity), neg_neg_of_pos (by positivity)⟩

theorem choose_ac {t h c : ℝ} (ht : 0 < t) (hh : 0 < h) (hc : t < c)
    (hi : c*t < t^2+h^2) : delaunay (kite t h c) ac := by
  have hp := ht.trans hc
  have hv : 0 < testValue t h c := mul_pos (by positivity) (sub_pos.mpr hi)
  rw [delaunay, kite_tests]
  exact ⟨convex ht hh hc, hv, hv, neg_neg_of_pos hv, neg_neg_of_pos hv⟩

theorem choose_bd {t h c : ℝ} (ht : 0 < t) (hh : 0 < h) (hc : t < c)
    (hi : t^2+h^2 < c*t) : delaunay (kite t h c) bd := by
  have hp := ht.trans hc
  have hv : testValue t h c < 0 := mul_neg_of_pos_of_neg (by positivity) (sub_neg.mpr hi)
  rw [delaunay, kite_tests]
  exact ⟨convex ht hh hc, hv, hv, neg_pos.mpr hv, neg_pos.mpr hv⟩

def frobenius (x y : Quad ℝ) :=
  Real.sqrt (distSq x.a y.a + distSq x.b y.b + distSq x.c y.c + distSq x.d y.d)

theorem movement (t h u : ℝ) (hu : 0 < u) :
    frobenius (kite t h (1-u)) (kite t h 1) = u := by
  simp [frobenius, kite, distSq, Real.sqrt_sq_eq_abs, abs_of_pos hu]

end
end GI
