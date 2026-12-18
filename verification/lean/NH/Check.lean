import NH.Chance
import Lean.Data.Json

open Lean NH

structure Fixture where
  id : String
  projection : Array (Array Int)
  labels : Array Int
  k : Nat
  deriving FromJson

def check (c : Fixture) : Except String Json := do
  let data := c.projection
  let n := data.size
  if c.k == 0 || c.k >= n then throw "invalid neighborhood size"
  if c.labels.size != n || data[0]!.isEmpty || !data.all (·.size == data[0]!.size) then
    throw "expected a rectangular projection with one label per row"
  let d : TNC.Matrix n Int := fun i j => (data[i.val]!.zip data[j.val]!).foldl
    (fun s z => s + (z.1 - z.2) * (z.1 - z.2)) (0 : Int)
  let cache := Array.ofFn fun i => Array.ofFn (d i)
  let Y : LCMC.Rows n := LCMC.byIndex fun i j => cache[i.val]![j.val]!
  let L : Fin n → Int := fun i => c.labels[i.val]!
  let values := Array.ofFn fun i => toString (fraction c.k L (Y i))
  -- Only exhaustive evaluation is capped. The chance theorem holds for all n.
  let permMean := if n ≤ 6 then Json.str (toString (shuffled c.k L Y)) else Json.null
  return Json.mkObj [("id", .str c.id), ("score", .str (toString (globalScore c.k L Y))),
    ("rows", toJson values), ("baseline", .str (toString (baseline L))),
    ("full", .str (toString (globalScore (n - 1) L Y))), ("shuffled", permMean)]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
