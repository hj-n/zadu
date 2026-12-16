import SRho.Limit
import Lean.Data.Json

open Lean

structure Fixture where
  id : String
  original : Array (Array Int)
  projection : Array (Array Int)
  groups : Option Nat
  deriving FromJson

def squared (data : Array (Array Int)) (i j : Nat) :=
  (data[i]!.zip data[j]!).foldl (fun s z => s + (z.1 - z.2)^2) (0 : Int)

/-- Count strictly shorter and strictly longer pairs once per distinct length. -/
def ranks (data : Array (Array Int)) : List Int :=
  let ids := List.range data.size
  let ds := ids.flatMap fun i => (ids.filter (i < ·)).map (squared data i)
  let table := ds.foldl (fun (t : Std.HashMap Int Int) a =>
    if t.contains a then t else
      t.insert a (ds.foldl (fun r b => if b < a then r+1 else if a < b then r-1 else r) 0)) {}
  ds.map fun d => table[d]!

def nearestRows (data : Array (Array Int)) :=
  let ids := List.range data.size
  ids.map fun i =>
    let rest := ids.filter (· != i)
    let d := squared data i
    let best := rest.foldl (fun r j => min r (d j)) (d rest.head!)
    rest.filter fun j => d j == best

def triples (g : Nat) (p : SRho.Slot → Int) :=
  ((List.range g).flatMap fun i =>
    List.ofFn fun a => #[SRho.coord p (i,a)]).toArray

def dot (a b : List Int) := (a.zip b).foldl (fun s z => s + z.1 * z.2) (0 : Int)

def check (c : Fixture) : Except String Json := do
  let n := c.original.size
  if n < 3 then throw "expected at least three observations"
  for data in #[c.original, c.projection] do
    if data.size != n || data[0]!.isEmpty || !data.all (·.size == data[0]!.size) then
      throw "expected aligned rectangular coordinates"
  if let some g := c.groups then
    if c.original != triples g SRho.x || c.projection != triples g SRho.y then
      throw "fixture differs from the proved family"
  let a := ranks c.original
  let b := ranks c.projection
  if a.sum != 0 || b.sum != 0 || dot a a == 0 || dot b b == 0 then
    throw "invalid centered rank vectors"
  return Json.mkObj [("id", .str c.id), ("pairs", toJson a.length),
    ("products", toJson #[dot a a, dot b b, dot a b]),
    ("original", toJson (nearestRows c.original)),
    ("projection", toJson (nearestRows c.projection))]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
