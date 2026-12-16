import SNC.Witness
import Lean.Data.Json

open Lean SNC SNC.Witness

/-- Evaluate the actual terms of the witness in each direction. -/
def direction (x y : List ℕ) : Json :=
  Json.mkObj [
    ("original", toJson x), ("projection", toJson y),
    ("cross", toJson ((block x y).map fun p => [toString p.1, toString p.2])),
    ("observed", .str (toString (observed x y))),
    ("bound", .str (toString (scale alpha))),
    ("loss", .str (toString (loss alpha (block x y)))),
    ("paper", .str (toString (paper x y))),
    ("theoretical", .str (toString (theoretical x y)))]

def main : IO Unit := IO.println (Json.arr #[direction X Y, direction Y X]).compress
