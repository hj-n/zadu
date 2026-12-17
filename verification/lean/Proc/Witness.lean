import Proc.Scale

noncomputable section
namespace Proc
open Finset Topo

def factor (m : ℕ) : ℝ := stretch m
def original (m : ℕ) : Map2 m := coordinates (X (stretch m)) 1
def projected (m : ℕ) : Map2 m := coordinates (Y (stretch m)) (factor m)

variable {m : ℕ}

/-- Only the original-space neighborhood enters the local fit. -/
def score (x y : Map2 m) (k : ℕ) :=
  (∑ p, localScore x y (closest x p k)) / (rows m : ℝ)

theorem factor_pos (hm : 0 < m) : 0 < factor m := by
  simp only [factor, stretch, Int.cast_pow, Int.cast_natCast]
  positivity

theorem compression (p : Cell m) :
    projected m p = ((original m p).1, (original m p).2 / (factor m)^2) := by
  have hs : (stretch m : ℝ) ≠ 0 := (factor_pos (Nat.zero_lt_of_lt p.1.isLt)).ne'
  simp only [original, projected, coordinates, X, Y, factor, Int.cast_mul, div_one]
  ext <;> dsimp <;> field_simp

theorem row_fit (p : Cell m) {k : ℕ} (hk : 2 ≤ k) (hm : k < m) :
    let S := closest (original m) p k
    0 < energy (original m) S ∧ localScore (original m) (projected m) S = 0 := by
  have hn : k < rows m := by rw [rows_eq]; nlinarith
  have he : closest (original m) p k = neighbors (X (stretch m)) p k :=
    scaled_neighbors _ one_pos p k
  have hc : 1 < (closest (original m) p k).card := by
    rw [he, neighbor_count strict_X p hn]
    omega
  apply translated _ _ _ (scaled_injective _ strict_X one_pos) hc
    (0, (projected m p).2 - (original m p).2)
  intro q hq
  rw [he] at hq
  have hr := same_row p q (lt_of_le_of_lt (mem_filter.mp hq).2.2 hm)
  rw [compression q, compression p]
  simp [original, coordinates, X, hr]

theorem proc_zero {k : ℕ} (hk : 2 ≤ k) (hm : k < m) :
    score (original m) (projected m) k = 0 := by
  unfold score
  rw [sum_eq_zero (fun p _ => (row_fit p hk hm).2), zero_div]

/-- P1. On the very same two planar configurations every original neighbor
is replaced, the matched Procrustes residual is zero and every TP cutoff is zero. -/
theorem joint (k : ℕ) (hk : 2 ≤ k) :
    let m := k + 1
    let x := original m
    let y := projected m
    rows m = (k+1)^2 ∧ k < rows m ∧
    (∀ p, Function.Injective (length x p) ∧ Function.Injective (length y p) ∧
      (closest x p k).card = k ∧ (closest y p k).card = k ∧
      Disjoint (closest x p k) (closest y p k) ∧
      0 < energy x (closest x p k) ∧ localScore x y (closest x p k) = 0) ∧
    score x y k = 0 ∧
    (∀ p r, 0 < r → r < rows m → 0 < ratioR x y p r) ∧
    (∀ t, 0 < t → t < rows m → tp x y t = 0) := by
  have hs := factor_pos (Nat.succ_pos k)
  obtain ⟨hN, hn, hx, hy, sets, positive, allzero⟩ := Topo.witness k (by omega)
  refine ⟨hN, hn, ?_, proc_zero hk (Nat.lt_succ_self k), ?_, ?_⟩
  · intro p
    have hc := sets p
    refine ⟨scaled_strict _ hx one_pos p, scaled_strict _ hy hs p,
      ?_, ?_, ?_, row_fit p hk (Nat.lt_succ_self k)⟩
    · exact (congrArg Finset.card (scaled_neighbors _ one_pos p k)).trans hc.1
    · exact (congrArg Finset.card (scaled_neighbors _ hs p k)).trans hc.2.1
    · unfold original projected
      rw [scaled_neighbors _ one_pos, scaled_neighbors _ hs]
      exact hc.2.2
  · intro p r hr ht
    rw [original, projected, scaled_ratio _ _ one_pos hs]
    exact positive p r hr ht
  · intro t ht hn'
    rw [original, projected, scaled_tp _ _ one_pos hs]
    exact allzero t ht hn'

end Proc
