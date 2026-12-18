import Topo.Rank
import Mathlib.Analysis.SpecialFunctions.Log.Basic

noncomputable section
namespace Topo
open Finset
variable {m : ℕ}

def d (z : Layout m) (p q : Cell m) : ℝ := Real.sqrt (sq (z p) (z q) : ℝ)

theorem sq_nn (a b : Plane) : 0 ≤ sq a b :=
  add_nonneg (sq_nonneg _) (sq_nonneg _)

theorem distance_order (z : Layout m) (p q r : Cell m) :
    d z p q < d z p r ↔ sq (z p) (z q) < sq (z p) (z r) := by
  have hn : (0 : ℝ) ≤ sq (z p) (z q) := by exact_mod_cast sq_nn (z p) (z q)
  rw [d, d, Real.sqrt_lt_sqrt_iff hn]
  exact_mod_cast Iff.rfl

theorem positive {z : Layout m} (hz : Strict z) {p q : Cell m} (h : q ≠ p) :
    0 < d z p q := by
  have he : sq (z p) (z q) ≠ sq (z p) (z p) := fun e => h (hz p e)
  have ht : 0 < sq (z p) (z q) := by
    simp [sq] at he
    exact lt_of_le_of_ne (sq_nn _ _) (Ne.symm (by simpa [sq] using he))
  exact Real.sqrt_pos.mpr (by exact_mod_cast ht)

theorem selected_pos {x y : Layout m} (hx : Strict x) (hy : Strict y)
    (p : Cell m) {r : ℕ} (hr : 0 < r) (hn : r < rows m) :
    0 < d x p (pick y p r) := by
  apply positive hx
  intro h
  have hp := pick_rank hy p hn
  rw [h, rank_self] at hp
  omega

/-- At each rank compare the same two IDs in both spaces. -/
def ratio (x y : Layout m) (p : Cell m) (r : ℕ) :=
  let a := pick x p r
  let b := pick y p r
  (d x p b / d x p a) * (d y p b / d y p a)

theorem ratio_pos {x y : Layout m} (hx : Strict x) (hy : Strict y)
    (p : Cell m) {r : ℕ} (hr : 0 < r) (hn : r < rows m) :
    0 < ratio x y p r :=
  mul_pos (div_pos (selected_pos hx hy p hr hn) (selected_pos hx hx p hr hn))
    (div_pos (selected_pos hy hy p hr hn) (selected_pos hy hx p hr hn))

def running (x y : Layout m) (p : Cell m) (t : ℕ) :=
  (∑ i ∈ range t, Real.log (ratio x y p (i+1))) / (2 * (t : ℝ))
def localSum (x y : Layout m) (p : Cell m) (k : ℕ) :=
  ∑ t ∈ range k, running x y p (t+1)
def score (x y : Layout m) (k : ℕ) :=
  (∑ p, localSum x y p k) / ((rows m : ℝ) * k)

variable {s : ℤ}

theorem pick_swap (hx : Strict (X s : Layout m)) (hy : Strict (Y s : Layout m))
    (p : Cell m) {r : ℕ} (hr : r < rows m) :
    pick (X s) p.swap r = (pick (Y s) p r).swap := by
  apply rank_inj hx p.swap
  rw [← rank_swap, pick_rank hx _ hr, pick_rank hy _ hr]

theorem d_swap (s : ℤ) (p q : Cell m) :
    d (X s) p.swap q.swap = d (Y s) p q := by simp only [d,sq_Y]

theorem reciprocal (hx : Strict (X s : Layout m)) (hy : Strict (Y s : Layout m))
    (p : Cell m) {r : ℕ} (hr : r < rows m) :
    ratio (X s) (Y s) p.swap r = (ratio (X s) (Y s) p r)⁻¹ := by
  have he : pick (Y s) p.swap r = (pick (X s) p r).swap := by
    simpa using congrArg Prod.swap (pick_swap hx hy p.swap hr).symm
  simp only [ratio, he, pick_swap hx hy p hr, d_swap]
  simp only [d, sq_Y, Prod.swap_swap]
  simp [mul_comm, inv_div]

theorem cancels (hx : Strict (X s : Layout m)) (hy : Strict (Y s : Layout m))
    (p : Cell m) {k : ℕ} (hk : k < rows m) :
    localSum (X s) (Y s) p.swap k = -localSum (X s) (Y s) p k := by
  unfold localSum
  rw [← sum_neg_distrib]
  refine sum_congr rfl fun t ht => ?_
  unfold running
  rw [← neg_div, ← sum_neg_distrib]
  refine congrArg (· / (2 * ((t+1 : ℕ) : ℝ))) (sum_congr rfl fun i hi => ?_)
  rw [reciprocal hx hy p (show i + 1 < rows m by
    have := mem_range.mp ht
    have := mem_range.mp hi
    omega), Real.log_inv]

/-- Every prefix cancels under transposition, including the full-rank cutoff. -/
theorem zero (hx : Strict (X s : Layout m)) (hy : Strict (Y s : Layout m))
    {k : ℕ} (hk : k < rows m) : score (X s : Layout m) (Y s) k = 0 := by
  let f := fun p : Cell m => localSum (X s) (Y s) p k
  have h : (∑ p : Cell m, f p.swap) = ∑ p, f p := (Equiv.prodComm (Fin m) (Fin m)).sum_comp f
  have g : (∑ p : Cell m, f p.swap) = -∑ p, f p := by
    rw [← sum_neg_distrib]
    exact sum_congr rfl fun p _ => cancels hx hy p hk
  have he : (∑ p, f p) = 0 := by linarith
  exact (congrArg (· / ((rows m : ℝ) * k)) he).trans (zero_div _)

/-- P1. The witness has k+1 rows and columns. Neighbor overlap vanishes up
to k, while the signed score vanishes at every admissible cutoff. -/
theorem witness (k : ℕ) (hk : 0 < k) :
    let m := k + 1
    let x : Layout m := X (stretch m)
    let y : Layout m := Y (stretch m)
    rows m = (k+1)^2 ∧ k < rows m ∧ Strict x ∧ Strict y ∧
    (∀ p, (neighbors x p k).card = k ∧ (neighbors y p k).card = k ∧
      Disjoint (neighbors x p k) (neighbors y p k)) ∧
    (∀ p r, 0 < r → r < rows m → 0 < ratio x y p r) ∧
    (∀ t, 0 < t → t < rows m → score x y t = 0) := by
  have hn : k < rows (k+1) := by rw [rows_eq]; nlinarith
  exact ⟨rows_eq _, hn, strict_X, strict_Y,
    fun p => ⟨neighbor_count strict_X p hn, neighbor_count strict_Y p hn,
      disjoint p (Nat.lt_succ_self k)⟩,
    fun p _ hr ht => ratio_pos strict_X strict_Y p hr ht,
    fun _ _ ht => zero strict_X strict_Y ht⟩

end Topo
