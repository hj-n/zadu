import Proc.Witness
import Lean.Data.Json

open Lean Topo

structure Fixture where
  id : String
  m : Nat
  deriving FromJson

/-- Multiply centered coordinates by the sample count to stay in integers. -/
def centered (xs : List Int) : List Int :=
  let total := xs.sum
  xs.map fun x => (xs.length : Int) * x - total

def dot (xs ys : List Int) := ((xs.zip ys).map fun p => p.1 * p.2).sum

/-- Along either selected axis each fit reduces to fitting two lines. The
absolute dot product chooses the better of the two orientations. -/
def check (c : Fixture) : Except String Json := do
  let m := c.m
  if m < 3 then throw "expected k ≥ 2"
  let s := stretch m
  let ids := List.finRange m
  let u := fun i : Fin m => axis m i
  let sorted := fun i : Fin m =>
    ((ids.erase i).mergeSort fun j l => decide (gap i j ≤ gap i l))
  let mut matched : ℚ := 0
  let mut released : ℚ := 0
  let mut energies := #[]
  for i in ids do
    let a := sorted i
    let x := centered (a.map u)
    let e := dot x x
    if e <= 0 then throw "invalid denominator"
    energies := energies.push e
    for j in ids do
      -- Y is represented in units of 1/s. Check both centered components.
      let dx := centered (a.map fun t => s * (X s (t,j)).1 - (Y s (t,j)).1)
      let dy := centered (a.map fun t => s * (X s (t,j)).2 - (Y s (t,j)).2)
      let loss := dot dx dx + dot dy dy
      if loss != 0 then throw "nonzero matched residual"
      matched := matched + (loss : ℚ) / (s^2 * e : Int)
      let y := centered ((sorted j).map u)
      let num : Int := s^2 * e + dot y y - 2*s*|dot x y|
      released := released + (num : ℚ) / (s^2 * e : Int)
  let n : ℚ := m*m
  let emin : ℚ := (energies.foldl min energies[0]! : Int)
  return Json.mkObj [("id", .str c.id), ("axis", toJson (ids.map u)), ("divisor", toJson s),
    ("min_energy", .str (toString (emin / ((m-1 : Nat) : ℚ)^2))),
    ("matched", .str (toString (matched / n))), ("released", .str (toString (released / n)))]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
