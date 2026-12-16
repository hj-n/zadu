import PR.Geometry
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace PR
open Finset

def avg (a : Lengths) := (∑ k, a k) / 15

def cross (a b : Lengths) := ∑ k, (a k - avg a) * (b k - avg b)

def pearson (a b : Lengths) :=
  cross a b / (Real.sqrt (cross a a) * Real.sqrt (cross b b))

def energy (L : ℝ) := (18 * (L - 2)^2 + 160) / 5

set_option maxHeartbeats 3200000
set_option maxRecDepth 8192

theorem means (L : ℝ) :
    avg (u L) = (9 * L + 12) / 15 ∧ avg (v L) = (9 * L + 12) / 15 := by
  constructor <;> norm_num [avg, u, v, Fin.sum_univ_succ, Matrix.cons_val] <;> ring

theorem products (L : ℝ) :
    cross (u L) (u L) = energy L ∧ cross (v L) (v L) = energy L ∧
    cross (u L) (v L) = energy L - 32 := by
  unfold cross
  rw [(means L).1, (means L).2]
  refine ⟨?_,?_,?_⟩ <;> norm_num [energy, u, v, Fin.sum_univ_succ, Matrix.cons_val] <;> ring

theorem energy_pos (L : ℝ) : 0 < energy L := by
  unfold energy
  positivity

theorem formula {L : ℝ} (h : 5 < L) :
    let a := lengths (X L)
    let b := lengths (Y L)
    0 < cross a a ∧ 0 < cross b b ∧
    pearson a b = 1 - 80 / (9 * (L - 2)^2 + 80) := by
  dsimp only
  obtain ⟨hx,hy⟩ := pair_lengths h
  obtain ⟨ha,hb,hc⟩ := products L
  rw [hx,hy,pearson,ha,hb,hc,Real.mul_self_sqrt (energy_pos L).le]
  refine ⟨energy_pos L,energy_pos L,?_⟩
  have he := energy_pos L
  have hd : 0 < 9 * (L - 2)^2 + 80 := by positivity
  field_simp
  unfold energy
  ring

def overlap (f g : Id → Id) : ℝ :=
  ((univ.filter fun i => f i = g i).card : ℝ) / 6

theorem zero_overlap : overlap nx ny = 0 := by
  have he : (univ.filter fun i => nx i = ny i) = ∅ :=
    eq_empty_of_forall_notMem fun i hi => changed i (mem_filter.mp hi).2
  simp [overlap, he]

/-- Every sufficiently large separation works for the same six observations. -/
theorem near_one {ε : ℝ} (he : 0 < ε) :
    ∃ B : ℝ, ∀ L > B,
      UniqueNearest (X L) nx ∧ UniqueNearest (Y L) ny ∧ overlap nx ny = 0 ∧
      (∀ i, nx i ≠ ny i) ∧
      0 < cross (lengths (X L)) (lengths (X L)) ∧
      0 < cross (lengths (Y L)) (lengths (Y L)) ∧
      1 - ε < pearson (lengths (X L)) (lengths (Y L)) ∧
      pearson (lengths (X L)) (lengths (Y L)) < 1 := by
  refine ⟨max 5 (80 / ε), fun L h => ?_⟩
  obtain ⟨hl,ht⟩ := max_lt_iff.mp h
  obtain ⟨hx,hy⟩ := unique_nearest hl
  obtain ⟨ha,hb,hr⟩ := formula hl
  refine ⟨hx,hy,zero_overlap,changed,ha,hb,?_⟩
  rw [hr]
  have hd : 0 < 9 * (L - 2)^2 + 80 := by positivity
  have hlt : L < 9 * (L - 2)^2 + 80 := by nlinarith [sq_nonneg (L - 3)]
  have he' : 80 / (9 * (L - 2)^2 + 80) < ε := by
    rw [div_lt_iff₀ hd, mul_comm, ← div_lt_iff₀ he]
    exact ht.trans hlt
  exact ⟨sub_lt_sub_left he' 1, sub_lt_self _ (by positivity)⟩

end PR
