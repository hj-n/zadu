import PR.Correlation
import Lean.Data.Json

open Lean

structure Fixture where
  id : String
  original : Array (Array Int)
  projection : Array (Array Int)
  gap : Option Int
  deriving FromJson

def squared (data : Array (Array Int)) (i j : Nat) :=
  (data[i]!.zip data[j]!).foldl (fun s z => s + (z.1 - z.2)^2) (0 : Int)

def geometry (data : Array (Array Int)) : Json :=
  let ids := List.range data.size
  let d := squared data
  let ds := ids.flatMap fun i => ((ids.filter (i < ·)).map (d i))
  let nearest := ids.map fun i =>
    let rest := ids.filter (· != i)
    rest.filter fun j => rest.all fun k => d i j ≤ d i k
  Json.mkObj [("squared", toJson ds), ("nearest", toJson nearest)]

def check (c : Fixture) : Except String Json := do
  let n := c.original.size
  if n < 3 then throw "expected at least three observations"
  for data in #[c.original, c.projection] do
    if data.size != n || data[0]!.isEmpty || !data.all (·.size == data[0]!.size) then
      throw "expected aligned rectangular coordinates"
  if let some L := c.gap then
    if L ≤ 5 || c.original != Array.ofFn (fun i => #[PR.X L i]) ||
        c.projection != Array.ofFn (fun i => #[PR.Y L i]) then
      throw "coordinates outside the proved family"
  return Json.mkObj [("id", .str c.id), ("original", geometry c.original),
    ("projection", geometry c.projection),
    ("maps", match c.gap with
      | none => .null
      | some _ => toJson #[Array.ofFn (fun i => (PR.nx i).val),
          Array.ofFn (fun i => (PR.ny i).val)])]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
