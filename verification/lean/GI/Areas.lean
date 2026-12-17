import GI.Geometry
import Mathlib.Tactic.FinCases

noncomputable section
namespace GI
open Diagonal

/-- Twice the areas on the same row triples in either space. -/
def areas (x : Quad ℝ) (e : Diagonal) : Fin 2 → ℝ :=
  let (a,b,c,d) := turns x
  match e with
  | ac => ![|a|, |b|]
  | bd => ![|c|, |d|]

def shares (x : Quad ℝ) (e : Diagonal) (i : Fin 2) :=
  areas x e i / ∑ j, areas x e j

def gap (f : ℝ) (x y : Quad ℝ) (e : Diagonal) :=
  score f (shares x e) (shares y e)

/-- Only projected faces must have positive area. -/
theorem valid {x y : Quad ℝ} {e : Diagonal}
    (hx : 0 < ∑ i, areas x e i) (hy : delaunay y e) :
    Shares (shares x e) (shares y e) := by
  have hp (i : Fin 2) : 0 < areas y e i := by
    obtain ⟨ha,hb,hc,hd⟩ := hy.1
    cases e <;> fin_cases i <;> simp [areas] <;> first
      | exact ha.ne | exact hb.ne | exact hc.ne | exact hd.ne
  have hs : 0 < ∑ i, areas y e i := by
    rw [Fin.sum_univ_two]
    exact add_pos (hp _) (hp _)
  constructor
  · intro i
    refine div_nonneg ?_ hx.le
    cases e <;> fin_cases i <;> simp [areas]
  · exact fun i => div_pos (hp i) hs
  · simp only [shares, div_eq_mul_inv, ← Finset.sum_mul, mul_inv_cancel₀ hx.ne']
  · simp only [shares, div_eq_mul_inv, ← Finset.sum_mul, mul_inv_cancel₀ hs.ne']

theorem total_pos {x : Quad ℝ} (hx : clockwise x) (e : Diagonal) :
    0 < ∑ i, areas x e i := by
  obtain ⟨ha,hb,hc,hd⟩ := hx
  rw [Fin.sum_univ_two]
  cases e <;> simp [areas] <;> first
    | exact add_pos (abs_pos.mpr ha.ne) (abs_pos.mpr hb.ne)
    | exact add_pos (abs_pos.mpr hc.ne) (abs_pos.mpr hd.ne)

theorem horizontal {t h c : ℝ} (hh : 0 < h) (hc : 0 < c) :
    shares (kite t h c) ac = ![(1:ℝ)/2, 1/2] := by
  have hp : 0 < h*c := by positivity
  funext i
  fin_cases i <;>
    simp [shares, areas, kite_turns, Fin.sum_univ_two, abs_of_pos hp] <;>
    field_simp <;> ring

theorem vertical {t h : ℝ} (hh : 0 < h) (ht : 0 < t) (ht' : t < 1) :
    shares (kite t h 1) bd = ![t, 1-t] := by
  have hp : 0 < 2*h*t := by positivity
  have hq : 0 < 2*h*(1-t) := mul_pos (by positivity) (sub_pos.mpr ht')
  have hs : 2*h*t + 2*h*(1-t) = 2*h := by ring
  funext i
  fin_cases i <;>
    simp [shares, areas, kite_turns, Fin.sum_univ_two, abs_of_pos hp,
      abs_of_pos hq, hs] <;> field_simp

theorem same (f : ℝ) (p : Fin 2 → ℝ) : score f p p = 0 := by
  simp [score, term]

theorem reversed {t f : ℝ} (ht : 0 < t) (hs : t ≤ 1/2) (hf : f ≤ 1/2) :
    score f ![1-t,t] ![t,1-t] = (1-2*t)/(1-t) := by
  have h : t ≤ 1-t := by linarith
  have hp : 0 < 1-t := by linarith
  have h₁ := cancel (a := 1-t) ht (show f ≤ max (1-t) t by
    rw [max_eq_left h]; linarith)
  have h₂ := cancel (a := t) hp (show f ≤ max t (1-t) by
    rw [max_eq_right h]; linarith)
  simp [score, Fin.sum_univ_two, h₁, h₂, max_eq_left h, max_eq_right h,
    abs_of_nonpos (sub_nonpos.mpr h), abs_of_nonneg (sub_nonneg.mpr h)]
  field_simp
  ring

end GI
