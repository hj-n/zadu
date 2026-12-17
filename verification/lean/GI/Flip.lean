import GI.Areas

noncomputable section
namespace GI
open Diagonal

/-- Solve the vertical score equation for the smaller projected share. -/
theorem parameter {r : ℝ} (hr : 0 ≤ r) (hr' : r < 1) :
    ∃ t : ℝ, 0 < t ∧ t ≤ 1/2 ∧ (1-2*t)/(1-t) = r := by
  have hd : 0 < 2-r := by linarith
  let t := (1-r)/(2-r)
  have ht : 0 < t := div_pos (by linarith) hd
  have hs : t ≤ 1/2 := by rw [div_le_iff₀ hd]; linarith
  refine ⟨t, ht, hs, ?_⟩
  rw [div_eq_iff (show 1-t ≠ 0 by linarith)]
  unfold t
  field_simp
  ring

/-- A fixed original works for every perturbation budget. Only the x
coordinate of C changes. Both projections have strictly unique diagonals. -/
theorem realize {r : ℝ} (hr : 0 ≤ r) (hr' : r < 1) :
    ∃ x : Quad ℝ, clockwise x ∧ ∀ δ : ℝ, 0 < δ → ∃ y z : Quad ℝ,
      y.a = z.a ∧ y.b = z.b ∧ y.c.2 = z.c.2 ∧ y.d = z.d ∧
      0 < frobenius y z ∧ frobenius y z < δ ∧
      (∀ d, delaunay y d ↔ d = ac) ∧ (∀ d, delaunay z d ↔ d = bd) ∧
      ∀ f : ℝ, f ≤ 1/2 → gap f x y ac = 0 ∧ gap f x z bd = r := by
  obtain ⟨t, ht, hs, he⟩ := parameter hr hr'
  have hl : t < 1 := by linarith
  have hp : 0 < 1-t := by linarith
  have hu : 1-t < 1 := by linarith
  refine ⟨kite (1-t) 1 1, convex hp one_pos hu, ?_⟩
  intro δ hδ
  let u := min (δ/2) (1/4)
  have hpos : 0 < u := lt_min (by positivity) (by norm_num)
  have hsmall : u ≤ 1/4 := min_le_right _ _
  have hδ' : u < δ := lt_of_le_of_lt (min_le_left _ _) (by linarith)
  let h := Real.sqrt (t*(1-u/2-t))
  have hd : 0 < t*(1-u/2-t) := mul_pos ht (by linarith)
  have hh : 0 < h := Real.sqrt_pos.mpr hd
  have hh' : h^2 = t*(1-u/2-t) := Real.sq_sqrt hd.le
  have left := choose_ac ht hh (show t < 1-u by linarith)
    (by nlinarith [mul_pos ht hpos])
  have right := choose_bd ht hh hl (by nlinarith [mul_pos ht hpos])
  refine ⟨kite t h (1-u), kite t h 1, rfl, rfl, rfl, rfl, ?_, ?_,
    unique left, unique right, ?_⟩
  · rwa [movement t h u hpos]
  · rwa [movement t h u hpos]
  · intro f hf
    constructor
    · rw [gap, horizontal one_pos one_pos, horizontal hh (by linarith), same]
    · rw [gap, vertical one_pos hp hu, vertical hh ht hl, sub_sub_cancel,
        reversed ht hs hf, he]

/-- P1. A strictly determined Delaunay flip can cost almost the entire range. -/
theorem jump (ε : ℝ) (hε : 0 < ε) :
    ∃ x : Quad ℝ, clockwise x ∧ ∀ δ : ℝ, 0 < δ → ∃ y z : Quad ℝ,
      y.a = z.a ∧ y.b = z.b ∧ y.c.2 = z.c.2 ∧ y.d = z.d ∧
      0 < frobenius y z ∧ frobenius y z < δ ∧
      (∀ d, delaunay y d ↔ d = ac) ∧ (∀ d, delaunay z d ↔ d = bd) ∧
      ∀ f : ℝ, f ≤ 1/2 → gap f x y ac = 0 ∧ 1-ε < gap f x z bd := by
  let r := max 0 (1-ε/2)
  have hl : 1-ε < r := lt_of_lt_of_le (by linarith : 1-ε < 1-ε/2) (le_max_right _ _)
  obtain ⟨x,hx,h⟩ := realize (le_max_left 0 (1-ε/2)) (max_lt one_pos (by linarith))
  refine ⟨x,hx,?_⟩
  intro δ hδ
  obtain ⟨y,z,ha,hb,hc,hd,hp,hs,hy,hz,hg⟩ := h δ hδ
  refine ⟨y,z,ha,hb,hc,hd,hp,hs,hy,hz,?_⟩
  intro f hf
  exact ⟨(hg f hf).1, (hg f hf).2.symm ▸ hl⟩

/-- P2, attainability. Four rows already realize the full half-open range. -/
theorem exact_range (f : ℝ) (hf : f ≤ 1/2) (r : ℝ) :
    (∃ (x y : Quad ℝ) (e : Diagonal), 0 < ∑ i, areas x e i ∧
      delaunay y e ∧ gap f x y e = r) ↔ 0 ≤ r ∧ r < 1 := by
  constructor
  · rintro ⟨x,y,e,hx,hy,rfl⟩
    obtain ⟨_,_,_,hn,hle,hu,hs⟩ := bounds (valid hx hy) f
    exact ⟨hn,lt_of_le_of_lt (hle.trans hu) hs⟩
  · rintro ⟨hr,hr'⟩
    obtain ⟨x,hx,h⟩ := realize hr hr'
    obtain ⟨_,z,_,_,_,_,_,_,_,hz,hg⟩ := h 1 one_pos
    exact ⟨x,z,bd,total_pos hx bd,(hz bd).mpr rfl,(hg f hf).2⟩

/-- P2, sharpness at every possible minimum share for two or more
triangles. One original triangle may have zero area. -/
theorem sharp_bound {t : ℝ} (ht : 0 < t) (hs : t ≤ 1/2) :
    ∃ x y : Quad ℝ, 0 < ∑ i, areas x bd i ∧ delaunay y bd ∧
      shares y bd 0 = t ∧ (∀ i, t ≤ shares y bd i) ∧
      ∀ f : ℝ, f ≤ 1/2 → gap f x y bd = 2*(1-t)/(2-t) := by
  have h : t < 1 := by linarith
  have hv : t^2 + (t/2)^2 < 1*t := by
    nlinarith [mul_le_mul_of_nonneg_left hs ht.le]
  have hy := vertical (show 0 < t/2 by positivity) ht h
  have hx : shares (kite 1 1 1) bd = ![1,0] := by
    funext i
    fin_cases i <;> norm_num [shares, areas, kite_turns, Fin.sum_univ_two]
  refine ⟨kite 1 1 1, kite t (t/2) 1, ?_, choose_bd ht (by positivity) h hv, ?_, ?_, ?_⟩
  · norm_num [areas, kite_turns, Fin.sum_univ_two]
  · rw [hy]; rfl
  · intro i
    rw [hy]
    fin_cases i <;> simp
    linarith
  · intro f hf
    have hp : 0 < 1-t := by linarith
    have h₁ := cancel (a := 1) ht (show f ≤ max 1 t by
      rw [max_eq_left h.le]; linarith)
    have h₂ := cancel (a := 0) hp (show f ≤ max 0 (1-t) by
      rw [max_eq_right hp.le]; linarith)
    rw [gap,hx,hy]
    simp [score, Fin.sum_univ_two, h₁, h₂, max_eq_left h.le, max_eq_right hp.le,
      abs_of_nonpos (sub_nonpos.mpr h.le), abs_of_pos hp]
    congr 1 <;> ring

end GI
