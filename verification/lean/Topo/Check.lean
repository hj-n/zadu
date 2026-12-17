import Topo.Score
import Lean.Data.Json

open Lean Topo

structure Fixture where
  id : String
  m : Nat
  compact : Bool
  original : Array (Array Int)
  projection : Array (Array Int)
  deriving FromJson

def layout {m : Nat} (z : Layout m) : Array (Array Int) :=
  let ids := List.finRange m
  (ids.flatMap fun i => ids.map fun j => #[ (z (i,j)).1, (z (i,j)).2 ]).toArray

def squares (z : Array (Array Int)) (i : Nat) :=
  z.map fun p => sq ((z[i]!)[0]!, (z[i]!)[1]!) (p[0]!,p[1]!)

def nearest (ds : Array Int) (m : Nat) : Except String (Array Nat) := do
  let ids := (Array.range ds.size).qsort fun i j => ds[i]! < ds[j]!
  for r in [1:ids.size] do
    if ds[ids[r-1]!]! >= ds[ids[r]!]! then throw "tied distances"
  return ids.extract 1 m

/-- Check each paired ratio via integer numerators and denominators of Q². -/
def check (c : Fixture) : Except String Json := do
  let m := c.m
  let s := if c.compact then (m : Int) else stretch m
  if m < 2 || c.original != layout (X s : Layout m) ||
      c.projection != layout (Y s : Layout m) then throw "unexpected grid"
  let mut terms := #[]
  let mut changed := 0
  for i in [0:m*m] do
    let x := squares c.original i
    let y := squares c.projection i
    let a ← nearest x m
    let b ← nearest y m
    let mut row := #[]
    for j in a, l in b do
      if b.contains j then throw "overlapping neighborhoods"
      let u := x[l]! * y[l]!
      let v := x[j]! * y[j]!
      if u <= 0 || v <= 0 then throw "nonpositive ratio"
      if u != v then changed := changed + 1
      row := row.push (u,v)
    terms := terms.push row
  for i in [0:m*m] do
    let j := (i % m) * m + i / m
    for a in terms[i]!, b in terms[j]! do
      if a.1 * b.1 != a.2 * b.2 then throw "failed reciprocal check"
  return Json.mkObj [("id", .str c.id), ("scale", toJson s), ("n", toJson terms.size),
    ("ranks", toJson (m-1)), ("nonunit", toJson changed)]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
