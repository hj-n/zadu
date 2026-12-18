import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Fin.VecNotation
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Prod
import Mathlib.Order.Interval.Finset.Nat
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace SRho
open Finset
abbrev Slot := Fin 3
abbrev Row := ℕ × Slot
abbrev Edge := (ℕ × ℕ) × (Slot × Slot)

def x : Slot → ℤ := ![0,1,3]
def y : Slot → ℤ := ![0,3,1]
def nx : Slot → Slot := ![1,0,1]
def ny : Slot → Slot := ![2,2,0]
def coord (p : Slot → ℤ) (i : Row) : ℤ := 10 * i.1 + p i.2
def rows (g : ℕ) := range g ×ˢ (univ : Finset Slot)
def nn (f : Slot → Slot) (i : Row) : Row := (i.1, f i.2)
def nearest (g : ℕ) (p : Slot → ℤ) (f : Slot → Slot) :=
  ∀ i ∈ rows g, nn f i ∈ rows g ∧ nn f i ≠ i ∧
    ∀ j ∈ rows g, j ≠ i → j ≠ nn f i →
      |coord p i - coord p (nn f i)| < |coord p i - coord p j|

def inside (p : Slot → ℤ) (f : Slot → Slot) :=
  ∀ a, 0 ≤ p a ∧ p a ≤ 3 ∧ f a ≠ a ∧ |p a - p (f a)| ≤ 2 ∧
    ∀ b, b ≠ a → b ≠ f a → |p a - p (f a)| < |p a - p b|

theorem local_maps : inside x nx ∧ inside y ny ∧ ∀ a, nx a ≠ ny a := by
  unfold inside
  decide +kernel

theorem unique_nearest {p : Slot → ℤ} {f : Slot → Slot} (hp : inside p f) (g : ℕ) :
    nearest g p f := by
  rintro ⟨i,a⟩ hi
  simp only [rows, mem_product, mem_univ, and_true] at hi
  refine ⟨by simpa [rows,nn] using hi, by simp [nn,(hp a).2.2.1], ?_⟩
  rintro ⟨j,b⟩ _ h₁ h₂
  simp only [nn, coord, add_sub_add_left_eq_sub] at *
  by_cases h : i = j
  · subst j
    rw [add_sub_add_left_eq_sub]
    exact (hp a).2.2.2.2 b (by simpa using h₁) (by simpa using h₂)
  · apply lt_of_le_of_lt (hp a).2.2.2.1
    have := (hp a).1
    have := (hp a).2.1
    have := (hp b).1
    have := (hp b).2.1
    rw [lt_abs]
    omega

theorem changed (g : ℕ) :
    nearest g x nx ∧ nearest g y ny ∧ (∀ i ∈ rows g, nn nx i ≠ nn ny i) ∧
    ((rows g).filter fun i => nn nx i = nn ny i).card = 0 := by
  have hd (i : Row) : nn nx i ≠ nn ny i := by simp [nn,local_maps.2.2 i.2]
  exact ⟨unique_nearest local_maps.1 g, unique_nearest local_maps.2.1 g,
    fun i _ => hd i, by simp [hd]⟩

/-- All slots in the two indicated ranges of group IDs. -/
def box (s t : Finset ℕ) : Finset Edge := (s ×ˢ t) ×ˢ univ
theorem box_card (s t : Finset ℕ) : (box s t).card = s.card * t.card * 9 := by
  simp [box, Fintype.card_prod]

def edges (g : ℕ) := (box (range g) (range g)).filter fun e =>
  e.1.1 < e.1.2 ∨ (e.1.1 = e.1.2 ∧ e.2.1 < e.2.2)

theorem mem_edges {g i j : ℕ} {a b : Slot} :
    ((i,j),a,b) ∈ edges g ↔ i < g ∧ j < g ∧ (i < j ∨ i = j ∧ a < b) := by
  simp [edges,box,and_assoc]

def gap (e : Edge) := e.1.2 - e.1.1
def dist (p : Slot → ℤ) (e : Edge) :=
  |coord p (e.1.2,e.2.2) - coord p (e.1.1,e.2.1)|

theorem band {g : ℕ} {p : Slot → ℤ} {f : Slot → Slot} (hp : inside p f)
    {e : Edge} (he : e ∈ edges g) :
    10 * (gap e : ℤ) - 3 ≤ dist p e ∧ dist p e ≤ 10 * (gap e : ℤ) + 3 := by
  rcases e with ⟨⟨i,j⟩,a,b⟩
  rw [mem_edges] at he
  have ha := hp a
  have hb := hp b
  simp only [dist, coord, gap, Int.ofNat_sub (show i ≤ j by omega)]
  rw [abs_le]
  constructor
  · exact le_trans (by omega) (le_abs_self _)
  · omega

theorem gap_order {g : ℕ} {p : Slot → ℤ} {f : Slot → Slot} (hp : inside p f)
    {e d : Edge} (he : e ∈ edges g) (hd : d ∈ edges g) (h : gap e < gap d) :
    dist p e < dist p d := by
  have := band hp he
  have := band hp hd
  omega

def flipSlot : Slot → Slot := ![0,2,1]
def within (s : Slot × Slot) : Slot × Slot :=
  if s.1 = 0 then (0,flipSlot s.2) else s
def perm (e : Edge) : Edge :=
  (e.1, if e.1.1 = e.1.2 then within e.2 else (flipSlot e.2.1, flipSlot e.2.2))

private theorem within_ok : ∀ a b : Slot, a < b →
    (within (a,b)).1 < (within (a,b)).2 ∧ within (within (a,b)) = (a,b) ∧
    |y b - y a| = |x (within (a,b)).2 - x (within (a,b)).1| := by decide +kernel

theorem perm_ok {g : ℕ} {e : Edge} (he : e ∈ edges g) :
    perm e ∈ edges g ∧ perm (perm e) = e ∧ dist y e = dist x (perm e) := by
  rcases e with ⟨⟨i,j⟩,a,b⟩
  obtain ⟨hi,hj,h⟩ := mem_edges.mp he
  rcases h with hij | ⟨rfl,hab⟩
  · have hf : ∀ a, flipSlot (flipSlot a) = a := by decide +kernel
    have hy : ∀ a, y a = x (flipSlot a) := by decide +kernel
    simp [perm,hij.ne,hf,dist,coord,hy,mem_edges,hi,hj,hij]
  · obtain ⟨ho,hr,hd⟩ := within_ok a b hab
    simp [perm,edges,box,hi,ho,hr,dist,coord,hd]

end SRho
