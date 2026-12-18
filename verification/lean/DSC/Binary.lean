import Mathlib.Algebra.Order.Archimedean.Basic
import LTNC.Bounds
import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Ring

/-! Strict nearest-centroid success for two nonempty classes. -/
namespace DSC
open Finset
variable {R : Type} [Field R] [LinearOrder R] [IsStrictOrderedRing R] {d : ℕ}

abbrev Points (R : Type) (d : ℕ) := ℕ → Fin d → R

def center (s : Finset ℕ) (x : Points R d) (j : Fin d) : R :=
  (∑ i ∈ s, x i j) / s.card

def sq (u v : Fin d → R) : R := ∑ j, (u j - v j)^2

def hits (s : Finset ℕ) (x : Points R d) (v : Fin d → R) :=
  s.filter fun i => sq (x i) (center s x) < sq (x i) v

def binary (s t : Finset ℕ) (x y : Points R d) : R :=
  (↑(hits s x (center t y)).card + ↑(hits t y (center s x)).card) /
    ((s.card : R) + t.card)

variable {s t : Finset ℕ} {x y : Points R d} {v : Fin d → R}

/-- The sum of squared-distance margins is the class size times the
squared distance between the two centers. -/
theorem margin_sum (hs : s.Nonempty) (x : Points R d) (v : Fin d → R) :
    ∑ i ∈ s, (sq (x i) v - sq (x i) (center s x)) =
      (s.card : R) * sq (center s x) v := by
  have hn : (s.card : R) ≠ 0 := by exact_mod_cast hs.card_pos.ne'
  unfold sq
  simp_rw [← sum_sub_distrib]
  rw [sum_comm, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  have hzero : (∑ i ∈ s, (x i j - center s x j)) = 0 := by
    rw [sum_sub_distrib, sum_const, nsmul_eq_mul, center, mul_div_cancel₀ _ hn, sub_self]
  have h (i : ℕ) : (x i j - v j)^2 - (x i j - center s x j)^2 =
      (x i j - center s x j) * (2 * (center s x j - v j)) +
      (center s x j - v j)^2 := by ring
  simp_rw [h]
  rw [sum_add_distrib, ← sum_mul, hzero, zero_mul, zero_add, sum_const, nsmul_eq_mul]

theorem one_hit (hs : s.Nonempty) (hne : center s x ≠ v) :
    1 ≤ (hits s x v).card := by
  obtain ⟨j,hj⟩ := Function.ne_iff.mp hne
  have hp : 0 < sq (center s x) v :=
    sum_pos' (fun _ _ => sq_nonneg _) ⟨j,mem_univ _,sq_pos_of_ne_zero (sub_ne_zero.mpr hj)⟩
  have hn : (0 : R) < s.card := by exact_mod_cast hs.card_pos
  have ht := mul_pos hn hp
  rw [← margin_sum hs x v] at ht
  apply card_pos.mpr
  by_contra he
  refine ht.not_ge (sum_nonpos fun i hi => sub_nonpos.mpr (le_of_not_gt fun h => ?_))
  exact he ⟨i, mem_filter.mpr ⟨hi,h⟩⟩

theorem binary_bounds (hs : s.Nonempty) (ht : t.Nonempty)
    (hne : center s x ≠ center t y) :
    2 / ((s.card : R) + t.card) ≤ binary s t x y ∧ binary s t x y ≤ 1 := by
  have hn : (0 : R) < s.card := by exact_mod_cast hs.card_pos
  have hp : (0 : R) < (s.card : R) + t.card := by positivity
  unfold binary
  constructor
  · apply div_le_div_of_nonneg_right _ hp.le
    have h := Nat.add_le_add (one_hit hs hne) (one_hit ht hne.symm)
    norm_num at h
    exact_mod_cast h
  · rw [div_le_iff₀ hp, one_mul]
    exact_mod_cast Nat.add_le_add (card_le_card (filter_subset _ s))
      (card_le_card (filter_subset _ t))

/-- n − 1 copies of a and one exceptional point (1 − 2n)a. -/
def extreme (n : ℕ) (a : R) : Points R 1 :=
  fun i _ => a + if i = 0 then -2 * n * a else 0

theorem extreme_center {n : ℕ} (hn : 0 < n) (a : R) :
    center (range n) (extreme n a) = fun _ => -a := by
  ext j
  have hp : (n : R) ≠ 0 := by exact_mod_cast hn.ne'
  simp [center, extreme, sum_add_distrib, hn, div_eq_iff hp]
  ring

theorem extreme_hits {n : ℕ} (hn : 0 < n) (a : R) (ha : a ≠ 0) :
    hits (range n) (extreme n a) (fun _ => a) = {0} := by
  unfold hits
  rw [extreme_center hn]
  ext i
  by_cases hi : i = 0
  · subst i
    have hp : (1 : R) ≤ n := by exact_mod_cast hn
    simp [sq, extreme, hn]
    nlinarith [mul_le_mul_of_nonneg_right hp (sq_nonneg a), sq_pos_of_ne_zero ha]
  · simp [sq, extreme, hi, sq_nonneg]

/-- Every pair of positive class sizes admits an example attaining the lower bound. -/
theorem sharp {m n : ℕ} (hm : 0 < m) (hn : 0 < n) :
    let x := extreme m (1 : R)
    let y := extreme n (-1 : R)
    center (range m) x ≠ center (range n) y ∧
    binary (range m) (range n) x y = 2 / ((m : R) + n) := by
  dsimp only
  rw [binary, extreme_center hm, extreme_center hn]
  simp only [neg_neg]
  rw [extreme_hits hm 1 one_ne_zero, extreme_hits hn (-1) (neg_ne_zero.mpr one_ne_zero)]
  constructor
  · intro h
    have := congrFun h 0
    norm_num at this
  · simp [one_add_one_eq_two]

theorem extreme_no_ties {n : ℕ} (hn : 0 < n) (a : R) (ha : a ≠ 0) :
    ∀ i ∈ range n, sq (extreme n a i) (center (range n) (extreme n a)) ≠
      sq (extreme n a i) (fun _ => a) := by
  intro i hi
  by_cases h : i = 0
  · have hh : i ∈ hits (range n) (extreme n a) (fun _ => a) := by
      rw [extreme_hits hn a ha, h]
      simp
    exact (mem_filter.mp hh).2.ne
  · rw [extreme_center hn]
    simp [sq, extreme, h]
    intro he
    exact ha (by linarith)

theorem balanced_small [Archimedean R] (ε : R) (he : 0 < ε) :
    ∃ n : ℕ, 0 < n ∧
      let x := extreme n (1 : R)
      let y := extreme n (-1 : R)
      center (range n) x ≠ center (range n) y ∧
      (∀ i ∈ range n, sq (x i) (center (range n) x) ≠ sq (x i) (center (range n) y)) ∧
      (∀ i ∈ range n, sq (y i) (center (range n) y) ≠ sq (y i) (center (range n) x)) ∧
      binary (range n) (range n) x y < ε := by
  obtain ⟨n,hn⟩ := exists_nat_gt (1 / ε)
  have hp : (0 : R) < n := (one_div_pos.mpr he).trans hn
  have hn' : 0 < n := by exact_mod_cast hp
  obtain ⟨hne,hval⟩ := sharp (R := R) hn' hn'
  refine ⟨n,hn',hne,?_,?_,?_⟩
  · rw [extreme_center hn' (-1 : R), neg_neg]
    exact extreme_no_ties hn' 1 one_ne_zero
  · rw [extreme_center hn' (1 : R)]
    exact extreme_no_ties hn' (-1) (neg_ne_zero.mpr one_ne_zero)
  · rw [hval, div_lt_iff₀ (add_pos hp hp)]
    linarith [(div_lt_iff₀ he).mp hn]

end DSC
