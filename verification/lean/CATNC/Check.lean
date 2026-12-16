import CATNC.Perfect
import Lean.Data.Json

/-! Exact values from the same functions used in the proofs. Input contains
only coordinates, k, labels, case ID and tie policy. No target values are read. -/
open Lean TNC

structure Fixture where
  id : String
  original : Array (Array Int)
  projection : Array (Array Int)
  k : Nat
  labels : Array Int
  ties : String
  deriving FromJson

def squared (rows : Array (Array Int)) (n : Nat) :=
  Array.ofFn fun i : Fin n => Array.ofFn fun j : Fin n =>
    (rows[i.val]!.zip rows[j.val]!).foldl (fun s z => s + (z.1 - z.2) ^ 2) (0 : Int)

/-- Cache evaluated ranks once. The stored row has the same rank function. -/
def tabulate {n m : Nat} (r : Rankings n (Fin m)) :=
  Vector.ofFn fun i => Vector.ofFn fun p => Vector.ofFn (r i p).rank

def cached {n m : Nat} (r : Rankings n (Fin m)) (table : Vector (Vector (Vector ℕ n) m) n)
    (ht : table = tabulate r) : Rankings n (Fin m) :=
  fun i p =>
    let f := fun j : Fin n => table[i.val][p.val][j.val]
    have e : f = (r i p).rank := by funext j; simp [f, ht, tabulate]
    ⟨f, by rw [e]; exact (r i p).self, by rw [e]; exact (r i p).lt,
      by rw [e]; exact (r i p).inj⟩

def results {m n : Nat} (name : String) (k : Nat)
    (L : Fin n → Int) (X Y : Matrix n Int) (policy : Fin m → Priority n) : Json :=
  let x := resolve X policy
  let y := resolve Y policy
  let tx := tabulate x
  let ty := tabulate y
  let a := cached x tx rfl
  let b := cached y ty rfl
  let column := fun (same : Bool) (x y : Rankings n (Fin m)) =>
    Json.arr (Array.ofFn fun i => Json.str (toString
      (mean fun p => CATNC.quality same k L (x i p) (y i p))))
  let two := fun (u v : ℚ) => toJson #[toString u, toString v]
  Json.mkObj [("id", .str name),
    ("scores", two (CATNC.caT k L a b) (CATNC.caC k L a b)),
    ("rows", .arr #[column false a b, column true b a]),
    ("reverse", two (CATNC.caT k L b a) (CATNC.caC k L b a)),
    ("ordinary", two (score k a b) (score k b a)),
    ("nh", two (CATNC.nh k L a) (CATNC.nh k L b)),
    ("qnx", .str (toString (CATNC.qnx k a b)))]

def check (c : Fixture) : Except String Json := do
  let n := c.original.size
  if c.k == 0 || c.k + 1 >= n then throw "invalid neighborhood size"
  for rows in #[c.original, c.projection] do
    if rows.size != n || rows[0]!.isEmpty || !rows.all (·.size == rows[0]!.size) then
      throw "expected two aligned rectangular inputs"
  if c.labels.size != n then throw "expected one label per row"
  let L : Fin n → Int := fun i => c.labels[i.val]!
  let dx := squared c.original n
  let dy := squared c.projection n
  let X : Matrix n Int := fun i j => dx[i.val]![j.val]!
  let Y : Matrix n Int := fun i j => dy[i.val]![j.val]!
  match c.ties with
  | "index" => return results c.id c.k L X Y (fun _ : Fin 1 => Equiv.refl _)
  | "expected" =>
    if n > 6 then throw "enumeration limited to six rows"
    -- Enumerate once and reuse the table for each row and each score.
    let orders := (permsOfList (List.finRange n)).toArray
    return results c.id c.k L X Y (fun p : Fin orders.size => orders[p])
  | _ => throw "unknown tie policy"

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
