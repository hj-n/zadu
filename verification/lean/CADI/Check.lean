import CADI.Sharp
import Lean.Data.Json

open Lean

structure Fixture where
  id : String
  original : Array Int
  projection : Array Int
  deriving FromJson

/-- Row 0 is the sole anchor. Enumerate unordered pairs on a real line.
The cosine for two nonzero displacements is the sign of their product. -/
def check (c : Fixture) : Except String Json := do
  let m := c.original.size - 1
  if m < 2 || c.projection.size != m+1 then throw "invalid layout"
  let ids := List.range' 1 m
  let offset := fun (x : Array Int) (i : Nat) => x[i]! - x[0]!
  for x in [c.original, c.projection] do
    if ids.any (fun i => offset x i == 0) then throw "zero ray"
  let cos := fun (x : Array Int) (i j : Nat) =>
    if offset x i * offset x j < 0 then (-1 : ℚ) else 1
  let mut total : ℚ := 0
  let mut count := 0
  for i in ids do
    for j in ids do
      if i < j then
        total := total + (cos c.original i j - cos c.projection i j)^2 / 4
        count := count + 1
  return Json.mkObj [("id", .str c.id), ("pairs", toJson count),
    ("loss", .str (toString total)), ("mean", .str (toString (total / count)))]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
