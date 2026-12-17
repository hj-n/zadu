import Stress.Sharp
import Lean.Data.Json

open Lean

structure Fixture where
  id : String
  n : Nat
  moved : Bool
  scale : Nat
  deriving FromJson

/-- Independently enumerate unordered pairs. For a moved spike pooled
fitted distances attain the minimum by Stress.pooled. For a scaled copy
the increasing linear fit has zero residual. -/
def check (c : Fixture) : Except String Json := do
  if c.n < 2 || c.scale == 0 || (c.moved && c.scale != 1) then throw "invalid spike"
  let ids := List.range c.n
  let x := ids.map fun i => if i == 0 then 1 else 0
  let y := ids.map fun i => if i == (if c.moved then 1 else 0) then c.scale else 0
  let pairs := ids.flatMap fun i => ((ids.drop (i+1)).map fun j => (i,j))
  let lengths := fun (z : List Nat) => pairs.map fun (i,j) => |(z[i]! : ℚ) - z[j]!|
  let u := lengths x
  let v := lengths y
  let dot := fun (a b : List ℚ) => ((a.zip b).map fun (p,q) => p*q).sum
  let xx := dot u u
  let yy := dot v v
  if xx <= 0 || yy <= 0 then throw "degenerate input"
  let a := dot u v / yy
  let errors := fun (s : ℚ) => ((u.zip v).map fun (p,q) => (p-s*q)^2).sum / xx
  let pred := fun (p : ℚ) => if c.moved then 2 / (c.n : ℚ) else c.scale * p
  let iso := ((u.zip v).map fun (p,q) => (q - pred p)^2).sum / yy
  return Json.mkObj [("id", .str c.id), ("pairs", toJson pairs.length),
    ("scale", .str (toString a)), ("squared", Json.mkObj [
      ("stress", .str (toString (errors 1))), ("sn_stress", .str (toString (errors a))),
      ("nm_stress", .str (toString iso))])]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
