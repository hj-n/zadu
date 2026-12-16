import IVM.Sharp
import Lean.Data.Json

open Lean IVM

structure Fixture where
  id : String
  n : Nat
  k : Nat
  endpoint : String
  deriving FromJson

def check (c : Fixture) : Except String Json := do
  let n := c.n
  let k := c.k
  if k < 2 || k >= n then throw "expected 2 ≤ k < n"
  if c.endpoint != "lower" && c.endpoint != "upper" then throw "unknown endpoint"
  let h := forced n k
  let lo := c.endpoint == "lower"
  let t := if lo then (if k == 2 then 1 else max 2 h) else h
  let x : Nat → Nat → ℤ := if lo then overlap t else separate
  let classes := List.range k
  let members := fun j => List.range (IVM.size n k t j)
  let ids := classes.flatMap fun j => (members j).map fun i => (j,i)
  if ids.length != n then throw "wrong number of rows"
  let row := fun j i =>
    let len := IVM.size n k t j
    let total := fun a =>
      ((members a).map fun b => (|(x j i) - (x a b)| : ℤ)).sum
    let within := (total j : ℚ) / (len - 1 : Nat)
    let away := (classes.filter (· != j)).map fun a => (total a : ℚ) / IVM.size n k t a
    let rival := away.foldl min away.head!
    if len == 1 || max within rival == 0 then (0 : ℚ)
    else (rival - within) / max within rival
  let scores := ids.map fun ji => row ji.1 ji.2
  let value := scores.sum / (n : ℚ)
  let expected := if lo then ((max 2 h : Nat) - (n : ℚ)) / n else ((n : ℚ) - h) / n
  if value != expected then throw "endpoint not attained"
  return Json.mkObj [("id", .str c.id), ("labels",toJson (ids.map Prod.fst)),
    ("coordinates",toJson (ids.map fun ji => x ji.1 ji.2)),
    ("scores",toJson (scores.map toString)), ("score",.str (toString value))]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
