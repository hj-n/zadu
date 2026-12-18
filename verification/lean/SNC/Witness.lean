import SNC.Bounds

namespace SNC.Witness

def X : List ℕ := [124,30,9,146,128]
def Y : List ℕ := [29,30,166,41,7]
def alpha : ℚ := 1/10

def ids (z : List ℕ) := List.range z.length
def others (z : List ℕ) (i : ℕ) := (ids z).erase i
def separation (z : List ℕ) (i j : ℕ) := (z[i]! - z[j]!) + (z[j]! - z[i]!)

/-- Count closer candidates, breaking ties by row ID. Rank starts at one. -/
def rank (z : List ℕ) (i t : ℕ) :=
  let d := separation z i
  1 + ((others z i).filter fun j =>
    decide (d j < d t ∨ (d j = d t ∧ j < t))).length

/-- The anchor has weight zero. Truncated subtraction gives 3, 2, 1, 0. -/
def rankWeight (z : List ℕ) (i t : ℕ) := if i = t then 0 else 4 - rank z i t

def dot (z : List ℕ) (ij : ℕ × ℕ) :=
  if ij.1 = ij.2 then 0 else
    ((ids z).map fun t => rankWeight z ij.1 t * rankWeight z ij.2 t).sum

def pairs (z : List ℕ) := (ids z).product (ids z)
def peak (z : List ℕ) := ((pairs z).map (dot z)).foldl max 0
def sim (z : List ℕ) (ij : ℕ × ℕ) : ℚ := (dot z ij : ℚ) / peak z
def changes (x y : List ℕ) (ij : ℕ × ℕ) := dist alpha (sim x ij) - dist alpha (sim y ij)
def observed (x y : List ℕ) := ((pairs x).map (changes x y)).foldl max 0

/-- Hold A = {0} and B = {1,2} fixed across the two normalizations. -/
def block (x y : List ℕ) : Block ℚ :=
  ([0].product [1,2]).map fun ij => (sim x ij, sim y ij)
def paper (x y : List ℕ) := score alpha (observed x y) [block x y]
def theoretical (x y : List ℕ) := score alpha (scale alpha) [block x y]

set_option maxHeartbeats 4000000
set_option maxRecDepth 8192

theorem no_ties : ∀ z ∈ [X,Y], ∀ i ∈ ids z, ((others z i).map (separation z i)).Nodup := by
  decide +kernel

theorem peaks : peak X = 10 ∧ peak Y = 12 := by
  decide +kernel

theorem point_maxima : observed X Y = 35/62 ∧ observed Y X = 100/253 := by
  decide +kernel

theorem cross : block X Y = [(3/10,5/12),(3/5,1)] ∧
    block Y X = [(5/12,3/10),(1,3/5)] := by
  decide +kernel

theorem gap : loss alpha (block X Y) = 620/1067 ∧
    observed X Y < loss alpha (block X Y) ∧ scale alpha = 100/11 := by
  rw [cross.1, point_maxima.1]
  decide +kernel

/-- P2. The same block contributes a negative score with the observed normalizer.
Exchanging the spaces gives the same example for the opposite direction. -/
theorem negative :
    paper X Y = -219/7469 ∧ paper X Y < 0 ∧ theoretical X Y = 454/485 ∧
    paper Y X = 1 ∧ theoretical Y X = 1 := by
  unfold paper theoretical
  rw [cross.1, cross.2, point_maxima.1, point_maxima.2]
  decide +kernel

end SNC.Witness
