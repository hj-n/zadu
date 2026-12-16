import DSC.Witness
import Lean.Data.Json

open Lean DSC Finset

structure Fixture where
  id : String
  projection : Array (Array Int)
  labels : Array Nat
  classes : Nat
  strict : Bool
  deriving FromJson

def check (c : Fixture) : Except String Json := do
  let k := c.classes
  let data := c.projection
  if k < 2 || c.labels.toList.toFinset != range k then
    throw "expected two or more observed labels coded from zero"
  if data.size != c.labels.size || data[0]!.isEmpty || !data.all (·.size == data[0]!.size) then
    throw "expected rectangular coordinates and one label per point"
  if c.id == "dsc_before_strict" || c.id == "dsc_after_strict" then
    let expected := if c.id == "dsc_before_strict" then Witness.input else Witness.output
    if data != expected || c.labels != #[0,0,1,1,2,2] || !c.strict then
      throw "witness differs from proved coordinates or labels"
  let d := data[0]!.size
  let u : Sample d := ⟨data.size, k, fun i => c.labels[i]!,
    fun i j => ((data[i]!)[j.val]! : Int)⟩
  let centers := Array.ofFn fun a : Fin k => Array.ofFn fun j => toString (u.mean a.val j)
  let wins := u.wins c.strict (range k)
  let hits := (List.range u.n).filter fun i => decide (i ∈ wins)
  let pairs := (List.range k).flatMap fun a =>
    ((List.range k).filter (a < ·)).map fun b => toString (u.score c.strict {a,b})
  return Json.mkObj [("id", .str c.id), ("centers", toJson centers),
    ("hits", toJson hits), ("score", .str (toString (u.allScore c.strict))),
    ("pairs", toJson pairs)]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
