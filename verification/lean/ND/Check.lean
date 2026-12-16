import ND.One
import Lean.Data.Json

open Lean ND

structure Fixture where
  id : String
  original : Array (Array Int)
  projection : Array (Array Int)
  k : Nat
  graph_mode : String
  deriving FromJson

def rows (data : Array (Array Int)) (n : Nat) : LCMC.Rows n :=
  let d : TNC.Matrix n Int := fun i j => (data[i.val]!.zip data[j.val]!).foldl
    (fun s z => s + (z.1 - z.2) * (z.1 - z.2)) (0 : Int)
  let cache := Array.ofFn fun i => Array.ofFn (d i)
  LCMC.byIndex fun i j => (cache[i.val]!)[j.val]!

def check (c : Fixture) : Except String Json := do
  let n := c.original.size
  if c.k == 0 || c.k >= n then throw "invalid neighborhood size"
  for data in #[c.original, c.projection] do
    if data.size != n || data[0]!.isEmpty || !data.all (·.size == data[0]!.size) then
      throw "expected two aligned rectangular inputs"
  let mode ← match c.graph_mode with
    | "directed" => pure Mode.directed
    | "undirected" => pure Mode.undirected
    | _ => throw "unknown ND graph mode"
  let a := rows c.original n
  let b := rows c.projection n
  let changed := Array.ofFn fun i => decide (neighbors mode c.k a i ≠ neighbors mode c.k b i)
  let same := decide (∀ i j, counts mode c.k a i j = counts mode c.k b i j)
  let sq := squared (similarity mode c.k a) (similarity mode c.k b)
  let boundSq : ℚ := if c.k = 1 then oneSq n else
    (n : ℚ) * ↑(n - 1 : ℕ) * ((width mode n c.k : ℚ) / c.k) ^ 2
  return Json.mkObj [("upper_squared", .str (toString boundSq)), ("id", .str c.id), ("graph_mode", .str c.graph_mode),
    ("changed", toJson changed), ("equal_counts", toJson same), ("squared", .str (toString sq))]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
