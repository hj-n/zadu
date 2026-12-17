import GI.Flip
import Lean.Data.Json

open Lean GI

structure Fixture where
  id : String
  original : Array (Array Int)
  projection : Array (Array Int)
  deriving FromJson

def points (rows : Array (Array Int)) : Except String (Array (Point Int)) := do
  if rows.size != 4 || rows.any (fun p => p.size != 2) then throw "expected four planar rows"
  return rows.map fun p => (p[0]!, p[1]!)

/-- Enumerate every row triple with integer predicates, in either orientation.
Keep both exact scores to exercise the floor even when it is active. -/
def check (c : Fixture) : Except String Json := do
  let x ← points c.original
  let y ← points c.projection
  let mut faces : Array (Array Nat) := #[]
  for (i,j,k,l) in [(0,1,2,3),(0,1,3,2),(0,2,3,1),(1,2,3,0)] do
    let s := turn y[i]! y[j]! y[k]! * inc y[i]! y[j]! y[k]! y[l]!
    if s == 0 then throw "non-strict predicate"
    if s < 0 then faces := faces.push #[i,j,k]
  if faces.size != 2 then throw "expected a convex quadrilateral"
  let area := fun (z : Array (Point Int)) (t : Array Nat) =>
    (|turn z[t[0]!]! z[t[1]!]! z[t[2]!]!| : Int)
  let a := faces.map (area x)
  let b := faces.map (area y)
  if a[0]! + a[1]! == 0 then throw "zero original total"
  let frac := fun (v : Array Int) => v.map fun (n : Int) => (n : ℚ) / (v[0]! + v[1]! : Int)
  let p := frac a
  let q := frac b
  let w := fun i : Nat => max p[i]! q[i]!
  let diff := fun i : Nat => |q[i]! - p[i]!|
  let loss := fun (f : ℚ) (i : Nat) => w i * (diff i / max (w i) f)
  let gi := fun (f : ℚ) => (loss f 0 + loss f 1) / (w 0 + w 1)
  let u := min q[0]! q[1]!
  return Json.mkObj [("id", .str c.id), ("faces", toJson faces),
    ("p", toJson (p.map toString)), ("q", toJson (q.map toString)),
    ("tv", .str (toString ((diff 0 + diff 1)/2))),
    ("bound", .str (toString (2*(1-u)/(2-u)))),
    ("paper", .str (toString (gi 0))), ("released", .str (toString (gi (1/1000000))))]

def main : IO Unit := do
  let input ← (← IO.getStdin).readToEnd
  let cases ← IO.ofExcept (Json.parse input >>= fromJson? (α := Array Fixture))
  let answers ← IO.ofExcept (cases.mapM check)
  IO.println (Json.arr answers).compress
