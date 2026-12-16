import KL.Scale
import Lean.Data.Json

/-! Exact geometry for all cases. For the scale example also evaluate
the rational Student probabilities used in the five comparisons. -/
open Lean

structure Fixture where
  id : String
  original : Array (Array Int)
  projection : Array (Array Int)
  deriving FromJson

def squared (data : Array (Array Int)) :=
  data.map fun x => data.map fun y =>
    (x.zip y).foldl (fun s z => s + (z.1 - z.2)^2) (0 : Int)

def tieCounts (data : Array (Array Int)) :=
  Array.ofFn fun i : Fin data.size =>
    let row := data[i.val]!
    let ds := row.extract 0 i.val ++ row.extract (i.val+1) row.size
    let d := ds.foldl min ds[0]!
    (ds.filter (· == d)).size

def scaleData : Json :=
  let scales : Array ℚ := #[1/25, 2/25, 2/5, 4/5, 1]
  let xs := Array.ofFn fun i => Array.ofFn (KL.Scale.x i)
  let ys := Array.ofFn fun i => #[KL.Scale.y i]
  let qs := scales.map fun t =>
    Array.ofFn fun i : Fin 6 => Array.ofFn fun j : Fin 6 =>
      if i == j then "0" else toString (KL.Scale.output t (i,j))
  Json.mkObj [("x", toJson xs), ("y", toJson ys), ("q", toJson qs)]

def check (c : Fixture) : Except String Json := do
  let n := c.original.size
  if n < 2 then throw "expected two or more observations"
  for data in #[c.original, c.projection] do
    if data.size != n || data[0]!.isEmpty || !data.all (·.size == data[0]!.size) then
      throw "expected aligned rectangular coordinates"
  let x := squared c.original
  return Json.mkObj [("id", .str c.id), ("original", toJson x),
    ("projection", toJson (squared c.projection)), ("ties", toJson (tieCounts x)),
    ("scale", if c.id == "kl_scale_tsne" then scaleData else .null)]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
