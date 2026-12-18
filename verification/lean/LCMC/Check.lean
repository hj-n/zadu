import LCMC.Score
import Lean.Data.Json

open Lean LCMC

structure Fixture where
  id : String
  original : Array (Array Int)
  projection : Array (Array Int)
  k : Nat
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
  let a := rows c.original n
  let b := rows c.projection n
  let values := Array.ofFn fun i => toString (localValue c.k (a i) (b i))
  return Json.mkObj [("id", .str c.id), ("score", .str (toString (globalScore c.k a b))),
    ("rows", toJson values), ("lower", .str (toString (lower (n - 1) c.k))),
    ("upper", .str (toString (upper (n - 1) c.k)))]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
