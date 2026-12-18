import TNC.Score
import Mathlib.Data.Prod.Lex

/-! Ranks from distance comparisons. Distance values can live in any linear order. -/
namespace TNC
open Finset
variable {n : ℕ} {D E : Type} [LinearOrder D] [LinearOrder E]

abbrev Matrix (n : ℕ) (D : Type) := Fin n → Fin n → D
abbrev Priority (n : ℕ) := Equiv.Perm (Fin n)

def key (X : Matrix n D) (i : Fin n) (p : Priority n) (j : Fin n) :=
  toLex (X i j, p j)

def earlier (X : Matrix n D) (i : Fin n) (p : Priority n) (j : Fin n) :=
  (univ.erase i).filter fun l => key X i p l < key X i p j

def position (X : Matrix n D) (i : Fin n) (p : Priority n) (j : Fin n) : ℕ :=
  if j = i then 0 else (earlier X i p j).card + 1

@[simp] theorem mem_earlier (X : Matrix n D) (i : Fin n) (p : Priority n) (j l : Fin n) :
    l ∈ earlier X i p j ↔ l ≠ i ∧ key X i p l < key X i p j := by simp [earlier]

theorem earlier_strict (X : Matrix n D) (i : Fin n) (p : Priority n)
    {j l : Fin n} (hj : j ≠ i) (h : key X i p j < key X i p l) :
    (earlier X i p j).card < (earlier X i p l).card := by
  apply card_lt_card
  have sub : earlier X i p j ⊆ earlier X i p l := by
    intro x hx
    rw [mem_earlier] at hx ⊢
    exact ⟨hx.1, lt_trans hx.2 h⟩
  exact (ssubset_iff_of_subset sub).mpr ⟨j, by simp [hj, h], by simp⟩

def ranks (X : Matrix n D) (i : Fin n) (p : Priority n) : Row i where
  rank := position X i p
  self := by simp [position]
  lt j := by
    by_cases hj : j = i
    · simpa [position, hj] using (Nat.zero_lt_of_lt i.isLt)
    rw [position, if_neg hj]
    have sub : earlier X i p j ⊆ univ.erase i := filter_subset _ _
    have hl := card_lt_card ((ssubset_iff_of_subset sub).mpr
      ⟨j, by simp [hj], by simp⟩)
    rw [card_erase_of_mem (mem_univ i), card_univ, Fintype.card_fin] at hl
    omega
  inj := by
    intro j l he
    unfold position at he
    split_ifs at he with hj hl hl
    · exact hj.trans hl.symm
    · rcases lt_trichotomy (key X i p j) (key X i p l) with h | h | h
      · have := earlier_strict X i p hj h
        omega
      · exact p.injective (congrArg (fun z => (ofLex z).2) h)
      · have := earlier_strict X i p hl h
        omega

variable {α : Type} [Fintype α]

def resolve (X : Matrix n D) (policy : α → Priority n) : Rankings n α :=
  fun i p => ranks X i (policy p)

def evaluate (k : ℕ) (X : Matrix n D) (Y : Matrix n E) (policy : α → Priority n) :=
  pair k (resolve X policy) (resolve Y policy)

def index (k : ℕ) (X : Matrix n D) (Y : Matrix n E) :=
  evaluate k X Y (fun _ : Unit => Equiv.refl _)

/-- Enumerate full row priorities. At a fixed anchor, each order of the other
rows occurs n times, once for each possible position of the excluded anchor. -/
def expected (k : ℕ) (X : Matrix n D) (Y : Matrix n E) :=
  evaluate k X Y (id : Priority n → Priority n)

/-- Distance order includes exact ties. No comparison to an anchor is needed. -/
def SameOrder (X : Matrix n D) (Z : Matrix n E) : Prop :=
  ∀ i j l, j ≠ i → l ≠ i → (X i j < X i l ↔ Z i j < Z i l)

theorem equal_ranks {X : Matrix n D} {Z : Matrix n E} (h : SameOrder X Z)
    (i : Fin n) (p : Priority n) : ranks X i p = ranks Z i p := by
  suffices he : position X i p = position Z i p by
    unfold ranks
    congr
  funext j
  unfold position
  split
  · rfl
  next hj =>
    suffices he : earlier X i p j = earlier Z i p j by rw [he]
    ext l
    by_cases hl : l = i
    · simp [hl]
    have hh : X i l = X i j ↔ Z i l = Z i j := by
      rw [le_antisymm_iff, le_antisymm_iff, ← not_lt, ← not_lt,
        h i j l hj hl, h i l j hl hj, not_lt, not_lt]
    simp only [mem_earlier, key, Prod.Lex.toLex_lt_toLex, h i l j hl hj, hh]

/-- P5. Each space may undergo its own order-preserving transformation. -/
theorem rank_invariance {D' E' : Type} [LinearOrder D'] [LinearOrder E']
    {X : Matrix n D} {Y : Matrix n E} {X' : Matrix n D'} {Y' : Matrix n E'}
    (k : ℕ) (policy : α → Priority n) (hx : SameOrder X X') (hy : SameOrder Y Y') :
    evaluate k X Y policy = evaluate k X' Y' policy := by
  have ex : resolve X policy = resolve X' policy :=
    funext fun i => funext fun p => equal_ranks hx i (policy p)
  have ey : resolve Y policy = resolve Y' policy :=
    funext fun i => funext fun p => equal_ranks hy i (policy p)
  rw [evaluate, evaluate, ex, ey]

theorem order_strictMono (X : Matrix n D) {f : D → E} (hf : StrictMono f) :
    SameOrder X (fun i j => f (X i j)) :=
  fun _ _ _ _ _ => hf.lt_iff_lt.symm

end TNC
