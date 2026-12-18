import Mathlib.Data.Real.Sqrt
import Mathlib.Topology.MetricSpace.Pseudo.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Order.Interval.Finset.Nat
import Mathlib.Data.Finset.Max
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

noncomputable section
namespace IVM
open Finset

/-- Index classes first, then observations within each class. Rows may coincide. -/
structure Data (α : Type) where
  k : ℕ
  hk : 2 ≤ k
  m : ℕ → ℕ
  hm : ∀ c, 0 < m c
  x : ℕ → ℕ → α

variable {α : Type}

namespace Data
variable (D : Data α)
def C := range D.k
def I (c : ℕ) := range (D.m c)
def N := ∑ c ∈ D.C, D.m c
def singles := D.C.filter fun c => D.m c = 1

theorem mp (c : ℕ) : (0 : ℝ) < D.m c := by exact_mod_cast D.hm c

theorem other (c : ℕ) : (D.C.erase c).Nonempty := by
  have hk := D.hk
  by_cases h : c = 0
  · exact ⟨1,by simp [C,h]; omega⟩
  · exact ⟨0,mem_erase.mpr ⟨Ne.symm h,mem_range.mpr (by omega)⟩⟩

variable [PseudoMetricSpace α]
def avg (c : ℕ) (z : α) := (∑ i ∈ D.I c, dist z (D.x c i)) / (D.m c : ℝ)
def a (c i : ℕ) := (∑ j ∈ D.I c, dist (D.x c i) (D.x c j)) / ((D.m c : ℝ) - 1)
def b (c i : ℕ) :=
  ((D.C.erase c).image fun t => D.avg t (D.x c i)).min' ((D.other c).image _)

def s (c i : ℕ) : ℝ :=
  if D.m c = 1 then 0 else (D.b c i - D.a c i) / max (D.a c i) (D.b c i)

def score := (∑ c ∈ D.C, ∑ i ∈ D.I c, D.s c i) / (D.N : ℝ)
def cost (c i : ℕ) := 1 + D.s c i
def mass (c : ℕ) := ∑ i ∈ D.I c, D.cost c i
def total := ∑ c ∈ D.C, D.mass c

theorem avg_nn (c : ℕ) (z : α) : 0 ≤ D.avg c z :=
  div_nonneg (sum_nonneg fun _ _ => dist_nonneg) (D.mp c).le

theorem a_nn (c i : ℕ) : 0 ≤ D.a c i := by
  have h : (1:ℝ) ≤ D.m c := by exact_mod_cast D.hm c
  exact div_nonneg (sum_nonneg fun _ _ => dist_nonneg) (sub_nonneg.mpr h)

theorem rival (c i : ℕ) : ∃ t ∈ D.C.erase c, D.b c i = D.avg t (D.x c i) := by
  obtain ⟨t,ht,he⟩ := mem_image.mp (min'_mem _ ((D.other c).image (fun t => D.avg t (D.x c i))))
  exact ⟨t,ht,he.symm⟩

theorem b_le {c t : ℕ} (ht : t ∈ D.C.erase c) (i : ℕ) :
    D.b c i ≤ D.avg t (D.x c i) := min'_le _ _ (mem_image_of_mem _ ht)

theorem b_nn (c i : ℕ) : 0 ≤ D.b c i := by
  obtain ⟨t,_,e⟩ := D.rival c i
  rw [e]
  exact D.avg_nn _ _

theorem cost_bounds (c i : ℕ) : 0 ≤ D.cost c i ∧ D.cost c i ≤ 2 := by
  have ha := D.a_nn c i
  have hb := D.b_nn c i
  unfold cost s
  split
  · norm_num
  by_cases h : 0 < max (D.a c i) (D.b c i)
  · have hl : -1 ≤ (D.b c i - D.a c i) / max (D.a c i) (D.b c i) := by
      rw [le_div_iff₀ h]; linarith [le_max_left (D.a c i) (D.b c i)]
    have hu : (D.b c i - D.a c i) / max (D.a c i) (D.b c i) ≤ 1 := by
      rw [div_le_iff₀ h]; linarith [le_max_right (D.a c i) (D.b c i)]
    constructor <;> linarith
  · rw [le_antisymm (le_of_not_gt h) (le_max_of_le_left ha)]
    norm_num

theorem mass_nn (c : ℕ) : 0 ≤ D.mass c := sum_nonneg fun _ _ => (D.cost_bounds _ _).1

theorem single_mass {c : ℕ} (h : D.m c = 1) : D.mass c = 1 := by
  simp [mass,I,cost,s,h]

theorem low_cost {c i : ℕ} (h : D.cost c i < 1) :
    D.b c i = D.cost c i * D.a c i := by
  by_cases hs : D.m c = 1
  · simp [cost,s,hs] at h
  have hb := D.b_nn c i
  have ha := D.a_nn c i
  have ht : D.b c i < D.a c i := by
    by_contra! h'
    have hz := div_nonneg (sub_nonneg.mpr h') (ha.trans (le_max_left _ (D.b c i)))
    simp only [cost,s,if_neg hs] at h
    linarith
  rw [cost,s,if_neg hs,max_eq_left ht.le,add_mul,div_mul_cancel₀ _ (hb.trans_lt ht).ne']
  ring

theorem total_eq : D.total = D.N + ∑ c ∈ D.C, ∑ i ∈ D.I c, D.s c i := by
  simp [total,mass,cost,sum_add_distrib,I,N]

end Data
end IVM
