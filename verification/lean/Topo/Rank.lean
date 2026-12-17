import Topo.Grid
import Mathlib.Order.Interval.Finset.Nat
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.EquivFin

namespace Topo
open Finset
variable {m : ℕ}
abbrev Layout (m : ℕ) := Cell m → Plane
def Strict (z : Layout m) : Prop :=
  ∀ p, Function.Injective (fun q => sq (z p) (z q))

def rows (m : ℕ) := Fintype.card (Cell m)
theorem rows_eq (m : ℕ) : rows m = m^2 := by simp [rows, pow_two]

/-- Count strictly closer points, including the anchor itself at rank zero. -/
def rank (z : Layout m) (p q : Cell m) : ℕ :=
  (univ.filter fun r => sq (z p) (z r) < sq (z p) (z q)).card

theorem rank_self (z : Layout m) (p : Cell m) : rank z p p = 0 := by
  apply card_eq_zero.mpr
  apply eq_empty_of_forall_notMem
  intro q h
  have hh := (mem_filter.mp h).2
  simp only [sq, sub_self] at hh
  nlinarith [sq_nonneg ((z p).1 - (z q).1), sq_nonneg ((z p).2 - (z q).2)]

theorem rank_lt (z : Layout m) (p q : Cell m) : rank z p q < rows m := by
  unfold rows rank
  rw [← card_univ]
  exact card_lt_card ((ssubset_iff_of_subset (filter_subset _ _)).mpr ⟨q, by simp⟩)

theorem rank_mono (z : Layout m) (p q r : Cell m)
    (h : sq (z p) (z q) < sq (z p) (z r)) : rank z p q < rank z p r := by
  apply card_lt_card
  have hs : (univ.filter fun t => sq (z p) (z t) < sq (z p) (z q)) ⊆
      (univ.filter fun t => sq (z p) (z t) < sq (z p) (z r)) :=
    fun t ht => mem_filter.mpr ⟨mem_univ _, lt_trans (mem_filter.mp ht).2 h⟩
  exact (ssubset_iff_of_subset hs).mpr ⟨q, by simp [h]⟩

theorem rank_inj {z : Layout m} (hz : Strict z) (p : Cell m) :
    Function.Injective (rank z p) := by
  intro q r e
  rcases lt_trichotomy (sq (z p) (z q)) (sq (z p) (z r)) with h | h | h
  · exact False.elim ((rank_mono z p q r h).ne e)
  · exact hz p h
  · exact False.elim ((rank_mono z p r q h).ne e.symm)

theorem rank_exists {z : Layout m} (hz : Strict z) (p : Cell m)
    (r : ℕ) (hr : r < rows m) : ∃ q, rank z p q = r := by
  let f : Cell m → Fin (rows m) := fun q => ⟨rank z p q, rank_lt z p q⟩
  have hb : Function.Bijective f :=
    (Fintype.bijective_iff_injective_and_card f).mpr
      ⟨fun _ _ h => rank_inj hz p (congrArg Fin.val h), by simp [rows]⟩
  obtain ⟨q,hq⟩ := hb.2 ⟨r, hr⟩
  exact ⟨q, congrArg Fin.val hq⟩

noncomputable def pick (z : Layout m) (p : Cell m) (r : ℕ) : Cell m :=
  open Classical in if h : ∃ q, rank z p q = r then h.choose else p

theorem pick_rank {z : Layout m} (hz : Strict z) (p : Cell m)
    {r : ℕ} (hr : r < rows m) : rank z p (pick z p r) = r := by
  have h := rank_exists hz p r hr
  rw [pick, dif_pos h]
  exact h.choose_spec

theorem strict_X : Strict (X (stretch m) : Layout m) := no_ties

theorem strict_Y : Strict (Y (stretch m) : Layout m) := by
  intro p q r h
  dsimp only at h
  rw [sq_Y, sq_Y] at h
  exact Prod.swap_injective (no_ties _ h)

theorem rank_swap (s : ℤ) (p q : Cell m) :
    rank (Y s) p q = rank (X s) p.swap q.swap := by
  apply card_bij' (fun t _ => t.swap) (fun t _ => t.swap)
  · intros; rfl
  · intros; rfl
  · intro t h
    simpa [sq_Y] using h
  · intro t h
    simpa [sq_Y] using h

theorem same_row (p q : Cell m) (h : rank (X (stretch m)) p q < m) :
    q.2 = p.2 := by
  by_contra hn
  have hg : 0 < gap p.2 q.2 := by
    have hu : axis m p.2 ≠ axis m q.2 := fun e => hn (axis_inj e).symm
    exact sq_pos_of_ne_zero (sub_ne_zero.mpr hu)
  have hc : (univ : Finset (Fin m)).card ≤ rank (X (stretch m)) p q := by
    apply card_le_card_of_injOn (fun i => (i,p.2))
    · intro i _
      exact mem_filter.mpr ⟨mem_univ _, dominates p (i,p.2) q (by simpa [gap] using hg)⟩
    · exact fun _ _ _ _ e => congrArg Prod.fst e
  simp only [card_univ, Fintype.card_fin] at hc
  exact (not_lt.mpr hc) h

def neighbors (z : Layout m) (p : Cell m) (k : ℕ) :=
  univ.filter fun q => 0 < rank z p q ∧ rank z p q ≤ k

theorem neighbor_count {z : Layout m} (hz : Strict z) (p : Cell m)
    {k : ℕ} (hk : k < rows m) : (neighbors z p k).card = k := by
  have he : (neighbors z p k).image (rank z p) = Icc 1 k := by
    ext r
    constructor
    · intro hr
      obtain ⟨q,hq,rfl⟩ := mem_image.mp hr
      exact mem_Icc.mpr (mem_filter.mp hq).2
    · intro hr
      have hh := mem_Icc.mp hr
      obtain ⟨q,hq⟩ := rank_exists hz p r (lt_of_le_of_lt hh.2 hk)
      exact mem_image.mpr ⟨q,mem_filter.mpr ⟨mem_univ _, by rw [hq]; exact hh⟩,hq⟩
  rw [← card_image_of_injective _ (rank_inj hz p), he, Nat.card_Icc]
  omega

theorem disjoint (p : Cell m) {k : ℕ} (hk : k < m) :
    Disjoint (neighbors (X (stretch m)) p k) (neighbors (Y (stretch m)) p k) := by
  apply disjoint_left.mpr
  intro q hx hy
  obtain ⟨hpos,hx'⟩ := (mem_filter.mp hx).2
  have hy' := (mem_filter.mp hy).2.2
  rw [rank_swap] at hy'
  have he : q = p := Prod.ext (same_row p.swap q.swap (lt_of_le_of_lt hy' hk))
    (same_row p q (lt_of_le_of_lt hx' hk))
  simp [he,rank_self] at hpos

end Topo
