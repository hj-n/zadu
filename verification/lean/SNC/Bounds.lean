import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

namespace SNC

/-- Each block lists the |A| × |B| corresponding similarities across two groups.
The first space is the original for Steadiness and the projection for Cohesiveness. -/
abbrev Block (F : Type) := List (F × F)

variable {F : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

def dist (a s : F) := 1 / (a + s)
def scale (a : F) := 1 / (a * (1 + a))
def avg (f : F × F → F) (b : Block F) := (b.map f).sum / (b.length : F)
def loss (a : F) (b : Block F) :=
  max 0 (dist a (avg Prod.fst b) - dist a (avg Prod.snd b))
def weight (bs : List (Block F)) := (bs.map List.length).sum
def total (a : F) (bs : List (Block F)) :=
  (bs.map fun b => (b.length : F) * loss a b).sum
def score (a d : F) (bs : List (Block F)) := 1 - total a bs / (d * weight bs)

def Valid (b : Block F) : Prop :=
  0 < b.length ∧ ∀ p ∈ b, (0 ≤ p.1 ∧ p.1 ≤ 1) ∧ (0 ≤ p.2 ∧ p.2 ≤ 1)

theorem scale_eq {a : F} (ha : 0 < a) : scale a = dist a 0 - dist a 1 := by
  unfold scale dist
  rw [add_zero, add_comm 1 a]
  have h : 0 < a + 1 := by positivity
  field_simp
  ring

theorem sum_bounds (f : F × F → F) (b : Block F)
    (h : ∀ p ∈ b, 0 ≤ f p ∧ f p ≤ 1) :
    0 ≤ (b.map f).sum ∧ (b.map f).sum ≤ (b.length : F) := by
  induction b with
  | nil => simp
  | cons p b ih =>
    have hp := h p (by simp)
    have ht := ih (fun q hq => h q (by simp [hq]))
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    exact ⟨add_nonneg hp.1 ht.1, by linarith⟩

theorem avg_bounds (f : F × F → F) (b : Block F) (hb : 0 < b.length)
    (h : ∀ p ∈ b, 0 ≤ f p ∧ f p ≤ 1) : 0 ≤ avg f b ∧ avg f b ≤ 1 := by
  have hp : (0 : F) < b.length := by exact_mod_cast hb
  obtain ⟨h₁,h₂⟩ := sum_bounds f b h
  exact ⟨div_nonneg h₁ hp.le, (div_le_iff₀ hp).mpr (by simpa using h₂)⟩

theorem loss_bounds {a : F} (ha : 0 < a) (b : Block F) (h : Valid b) :
    0 ≤ loss a b ∧ loss a b ≤ scale a := by
  have hx := (avg_bounds Prod.fst b h.1 (fun p hp => (h.2 p hp).1)).1
  have hy := avg_bounds Prod.snd b h.1 (fun p hp => (h.2 p hp).2)
  have hl : dist a (avg Prod.fst b) ≤ dist a 0 :=
    one_div_le_one_div_of_le (by simpa using ha) (add_le_add_left hx a)
  have hr : dist a 1 ≤ dist a (avg Prod.snd b) :=
    one_div_le_one_div_of_le (add_pos_of_pos_of_nonneg ha hy.1) (add_le_add_left hy.2 a)
  refine ⟨le_max_left _ _, max_le (by unfold scale; positivity) ?_⟩
  rw [scale_eq ha]
  exact sub_le_sub hl hr

theorem total_bounds {a : F} (ha : 0 < a) (bs : List (Block F))
    (h : ∀ b ∈ bs, Valid b) :
    0 ≤ total a bs ∧ total a bs ≤ scale a * weight bs := by
  induction bs with
  | nil => simp [total, weight]
  | cons b bs ih =>
    have hb := loss_bounds ha b (h b (by simp))
    have ht := ih (fun c hc => h c (by simp [hc]))
    change 0 ≤ (b.length : F) * loss a b + total a bs ∧
      (b.length : F) * loss a b + total a bs ≤ scale a * (↑(b.length + weight bs) : F)
    rw [Nat.cast_add, mul_add, mul_comm (scale a) (b.length : F)]
    exact ⟨add_nonneg (mul_nonneg (by positivity) hb.1) ht.1,
      add_le_add (mul_le_mul_of_nonneg_left hb.2 (by positivity)) ht.2⟩

/-- P1. This applies separately to either direction and permits repeated blocks. -/
theorem bounded {a : F} (ha : 0 < a) (bs : List (Block F))
    (h : ∀ b ∈ bs, Valid b) (hw : 0 < weight bs) :
    0 ≤ score a (scale a) bs ∧ score a (scale a) bs ≤ 1 := by
  have hd : 0 < scale a * weight bs := by unfold scale; positivity
  obtain ⟨hl,hu⟩ := total_bounds ha bs h
  exact ⟨sub_nonneg.mpr ((div_le_iff₀ hd).mpr (by simpa using hu)),
    sub_le_self _ (div_nonneg hl hd.le)⟩

end SNC
