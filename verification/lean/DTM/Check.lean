import DTM.Chazal
import Lean.Data.Json

/-! Exact inputs to exp and sqrt. The Python checker encloses the remaining
real arithmetic separately. No expected scores are passed to this program. -/
open Lean DTM

structure Fixture where
  id : String
  original : Array (Array Int)
  projection : Array (Array Int)
  method : String
  numerator : Nat
  denominator : Nat
  deriving FromJson

def profile (data : Array (Array Int)) (method : String) (p : ℚ) : Except String Json := do
  let rows := data.map fun x => data.map fun y =>
    (x.zip y).foldl (fun s z => s + (z.1 - z.2)^2) (0 : Int)
  let diam := rows.foldl (fun d row => row.foldl max d) (0 : Int)
  if diam == 0 then throw "zero diameter"
  let sq := rows.map fun r => r.map fun v : Int => (v : ℚ) / diam
  if method == "topoae" then
    return toJson (sq.map fun r => r.map fun z => toString (-z / p))
  let a := (data.size : ℚ) * p
  let terms := sq.map fun r =>
    let sorted := (r.toList.mergeSort).toArray
    toString (weighted a fun j => sorted[j]?.getD 0)
  return toJson terms

def check (c : Fixture) : Except String Json := do
  let n := c.original.size
  if n < 2 || c.denominator == 0 || c.numerator == 0 then throw "invalid DTM parameters"
  let p := (c.numerator : ℚ) / c.denominator
  if c.method == "chazal" then
    if n * p ≤ 1 || p ≥ 1 then throw "mass must be between 1/n and 1"
  else if c.method != "topoae" then throw "unknown DTM method"
  for data in #[c.original, c.projection] do
    if data.size != n || data[0]!.isEmpty || !data.all (·.size == data[0]!.size) then
      throw "expected aligned rectangular coordinates"
  let x ← profile c.original c.method p
  let y ← profile c.projection c.method p
  return Json.mkObj [("id", .str c.id), ("method", .str c.method),
    ("original", x), ("projection", y)]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
