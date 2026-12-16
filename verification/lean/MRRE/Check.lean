import MRRE.Score
import Lean.Data.Json

open Lean MRRE

structure Fixture where
  id : String
  original : Array (Array Int)
  projection : Array (Array Int)
  k : Nat
  normalization : String
  deriving FromJson

def rows (data : Array (Array Int)) (n : Nat) : Rows n :=
  let d : TNC.Matrix n Int := fun i j => (data[i.val]!.zip data[j.val]!).foldl
    (fun s z => s + (z.1 - z.2) * (z.1 - z.2)) (0 : Int)
  let cache := Array.ofFn fun i => Array.ofFn (d i)
  byIndex fun i j => cache[i.val]![j.val]!

def check (c : Fixture) : Except String Json := do
  let n := c.original.size
  if c.k == 0 || c.k >= n then throw "invalid neighborhood size"
  for data in #[c.original, c.projection] do
    if data.size != n || data[0]!.isEmpty || !data.all (·.size == data[0]!.size) then
      throw "expected two aligned rectangular inputs"
  let mode ← match c.normalization with
    | "theoretical" => pure Normalization.theoretical
    | "paper" => pure Normalization.paper
    | _ => throw "unknown normalization"
  let a := rows c.original n
  let b := rows c.projection n
  let scores := pair mode c.k a b
  let column := fun (x y : Rows n) =>
    Json.arr (Array.ofFn fun i => Json.str (toString (quality mode c.k (x i) (y i))))
  return Json.mkObj [("id", .str c.id), ("normalization", .str c.normalization),
    ("divisor", .str (toString (divisor mode n c.k))),
    ("scores", toJson #[toString scores.1, toString scores.2]),
    ("rows", .arr #[column b a, column a b])]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
