import Proc.Fit
import Topo.Score

noncomputable section
namespace Proc
open Finset Topo
variable {m : ℕ}

abbrev Map2 (m : ℕ) := Cell m → Point
def coordinates (z : Layout m) (c : ℝ) : Map2 m :=
  fun p => ((z p).1 / c, (z p).2 / c)
def length (z : Map2 m) (p q : Cell m) := Real.sqrt (normSq (z p - z q))
def position (z : Map2 m) (p q : Cell m) :=
  (univ.filter fun r => length z p r < length z p q).card
def closest (z : Map2 m) (p : Cell m) (k : ℕ) :=
  univ.filter fun q => 0 < position z p q ∧ position z p q ≤ k
def select (z : Map2 m) (p : Cell m) (r : ℕ) : Cell m :=
  open Classical in if h : ∃ q, position z p q = r then h.choose else p

def ratioR (x y : Map2 m) (p : Cell m) (r : ℕ) :=
  let a := select x p r
  let b := select y p r
  (length x p b / length x p a) * (length y p b / length y p a)

def tp (x y : Map2 m) (k : ℕ) :=
  (∑ p, ∑ t ∈ range k,
    (∑ i ∈ range (t+1), Real.log (ratioR x y p (i+1))) / (2 * ((t+1 : ℕ) : ℝ))) /
      ((rows m : ℝ) * k)

variable (z : Layout m) {c : ℝ}

theorem scaled_length (hc : 0 < c) (p q : Cell m) :
    length (coordinates z c) p q = d z p q / c := by
  have hn : (0 : ℝ) ≤ sq (z p) (z q) := by exact_mod_cast sq_nn (z p) (z q)
  have he : normSq (coordinates z c p - coordinates z c q) =
      (sq (z p) (z q) : ℝ) / c^2 := by
    simp only [normSq, coordinates, Prod.fst_sub, Prod.snd_sub, Topo.sq]
    push_cast
    ring
  rw [length, he, Real.sqrt_div hn, Real.sqrt_sq hc.le, d]

theorem scaled_rank (hc : 0 < c) (p q : Cell m) :
    position (coordinates z c) p q = rank z p q := by
  simp only [position, rank, scaled_length z hc, div_lt_div_iff_of_pos_right hc, distance_order]

theorem scaled_neighbors (hc : 0 < c) (p : Cell m) (k : ℕ) :
    closest (coordinates z c) p k = neighbors z p k := by
  simp only [closest, neighbors, scaled_rank z hc]

theorem scaled_pick (hc : 0 < c) (p : Cell m) (r : ℕ) :
    select (coordinates z c) p r = pick z p r := by
  have he : position (coordinates z c) p = rank z p := funext (scaled_rank z hc p)
  unfold select pick
  simp only [he]

theorem scaled_strict (hz : Strict z) (hc : 0 < c) (p : Cell m) :
    Function.Injective (length (coordinates z c) p) := by
  intro q r h
  apply rank_inj hz p
  rw [← scaled_rank z hc, ← scaled_rank z hc]
  simp only [position, h]

theorem scaled_injective (hz : Strict z) (hc : 0 < c) :
    Function.Injective (coordinates z c) := by
  intro p q h
  apply scaled_strict z hz hc p
  simp only [length, h]

theorem scaled_ratio (x y : Layout m) {a b : ℝ} (ha : 0 < a) (hb : 0 < b)
    (p : Cell m) (r : ℕ) :
    ratioR (coordinates x a) (coordinates y b) p r = ratio x y p r := by
  simp only [ratioR, ratio, scaled_pick x ha, scaled_pick y hb, scaled_length x ha,
    scaled_length y hb, div_div_div_cancel_right₀ ha.ne', div_div_div_cancel_right₀ hb.ne']

theorem scaled_tp (x y : Layout m) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (t : ℕ) :
    tp (coordinates x a) (coordinates y b) t = Topo.score x y t := by
  simp only [tp, Topo.score, localSum, running, scaled_ratio x y ha hb]

end Proc
