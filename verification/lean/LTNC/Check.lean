import LTNC.Bounds
import Lean.Data.Json

/-! Evaluate the proved aggregation on small integer DSC examples. The
centroid computation here supplies inputs to the theorem. -/
open Lean LTNC Finset

structure Fixture where
  id : String
  original : Array (Array Int)
  projection : Array (Array Int)
  labels : Array Nat
  classes : Nat
  strict : Bool
  author : Bool
  deriving FromJson

def values (data : Array (Array Int)) (labels : Array Nat) (strict : Bool) : Scores ℚ :=
  let center := fun c j =>
    let rows := (range labels.size).filter (fun i => labels[i]! = c)
    (∑ i ∈ rows, ((data[i]![j]! : Int) : ℚ)) / rows.card
  let dist := fun i c =>
    ∑ j ∈ range data[0]!.size, (((data[i]![j]! : Int) : ℚ) - center c j) ^ 2
  fun p =>
    let rows := (range labels.size).filter (fun i => labels[i]! ∈ p)
    let hits := rows.filter fun i =>
      let a := labels[i]!
      ∀ b ∈ p, b = a ∨ dist i a < dist i b ∨
        (strict = false ∧ dist i a = dist i b ∧ a < b)
    (hits.card : ℚ) / rows.card

def check (c : Fixture) : Except String Json := do
  let k := c.classes
  if k < 2 || c.labels.toList.toFinset != range k then
    throw "expected at least two observed labels coded from zero"
  for data in #[c.original, c.projection] do
    if data.size != c.labels.size || data[0]!.isEmpty || !data.all (·.size == data[0]!.size) then
      throw "expected rectangular coordinates and one label per point"
  if c.author && c.strict then
    throw "the author scale requires first-label ties"
  let transform (v : Scores ℚ) : Scores ℚ :=
    fun p => if c.author then 2 * v p - 1 else v p
  let x := transform (values c.original c.labels c.strict)
  let y := transform (values c.projection c.labels c.strict)
  let n := (pairs k).card
  -- The bounded-input theorem does not apply to the author scale.
  let lower : ℚ := (↑((n + 1) / 2 : Nat) : ℚ) / n
  return Json.mkObj [("id", .str c.id), ("pairs", toJson n),
    ("sizes", toJson #[(charged k x y).card, (charged k y x).card]),
    ("scores", toJson #[toString (score k x y), toString (score k y x)]),
    ("lower", if c.author then Json.null else .str (toString lower))]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
