import TNC
import Lean.Data.Json

/-! Exact values from the same functions used in the proofs. Input contains
only coordinates, k, case ID and tie policy. No target values are read. -/
open Lean TNC

structure Fixture where
  id : String
  original : Array (Array Int)
  projection : Array (Array Int)
  k : Nat
  ties : String
  deriving FromJson

def squared (rows : Array (Array Int)) (n : Nat) : Matrix n Int :=
  fun i j => (rows[i.val]!.zip rows[j.val]!).foldl
    (fun s z => s + (z.1 - z.2) * (z.1 - z.2)) 0

def results {α : Type} [Fintype α] {n : Nat} (name : String) (k : Nat)
    (X Y : Matrix n Int) (policy : α → Priority n) : Json :=
  let a := resolve X policy
  let b := resolve Y policy
  let scores := evaluate k X Y policy
  let column := fun (x y : Rankings n α) =>
    Json.arr (Array.ofFn fun i => Json.str (toString (rowMean k x y i)))
  Json.mkObj [("id", .str name),
    ("scores", toJson #[toString scores.1, toString scores.2]),
    ("rows", .arr #[column a b, column b a])]

def check (c : Fixture) : Except String Json := do
  let n := c.original.size
  if c.k == 0 || c.k + 1 >= n then throw "invalid neighborhood size"
  for rows in #[c.original, c.projection] do
    if rows.size != n || rows[0]!.isEmpty || !rows.all (·.size == rows[0]!.size) then
      throw "expected two aligned rectangular inputs"
  let X := squared c.original n
  let Y := squared c.projection n
  match c.ties with
  | "index" => return results c.id c.k X Y (fun _ : Unit => Equiv.refl _)
  | "expected" =>
    if n > 7 then throw "enumeration limited to seven rows"
    return results c.id c.k X Y (id : Priority n → Priority n)
  | _ => throw "unknown tie policy"

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
