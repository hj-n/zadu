import MRRE.Exchange

namespace MRRE
open Finset TNC
variable {n k : ℕ} {i : Fin n}

/-- At cut m the first m positions receive the m largest ranks in descending
order. The others receive the remaining ranks in ascending order. -/
def assign (n m r : ℕ) := if r = 0 then 0 else if r ≤ m then n - r else r - m

def candidate (m : ℕ) (a : Row i) : Row i where
  rank j := assign n m (a.rank j)
  self := by simp [assign, a.self]
  lt j := by
    have := a.lt j
    unfold assign
    split_ifs <;> omega
  inj := by
    intro x y he
    have := a.lt x
    have := a.lt y
    apply a.inj
    dsimp only [assign] at he
    split_ifs at he <;> omega

def cost (n k m : ℕ) : ℚ := ∑ r ∈ range (min n (k+1)), term k r (assign n m r)

def theoretical (n k : ℕ) : ℚ :=
  (range (k+1)).sup' (by exact ⟨0, by simp⟩) (cost n k)

theorem candidate_cost (k m : ℕ) (a : Row i) :
    err k a (candidate m a) = cost n k m := by
  have he : err k a (candidate m a) = ∑ r ∈ range n, term k r (assign n m r) := by
    rw [← a.image, sum_image a.inj.injOn]
    rfl
  rw [he, cost]
  symm
  apply sum_subset (range_mono (min_le_left _ _))
  intro r hr hr'
  simp only [mem_range] at hr hr'
  exact if_neg (by omega)

theorem interval_count (a : Row i) (lo hi : ℕ) (hh : hi ≤ n) :
    (univ.filter fun j => lo < a.rank j ∧ a.rank j < hi).card = hi - lo - 1 := by
  have he : (univ.filter fun j => lo < a.rank j ∧ a.rank j < hi).image a.rank =
      Ioo lo hi := by
    ext r
    rw [mem_image, mem_Ioo]
    constructor
    · rintro ⟨j, hj, rfl⟩
      exact (mem_filter.mp hj).2
    · intro hr
      have hm : r ∈ univ.image a.rank := by rw [a.image, mem_range]; omega
      obtain ⟨j, _, rfl⟩ := mem_image.mp hm
      exact ⟨j, mem_filter.mpr ⟨mem_univ _, hr⟩, rfl⟩
  rw [← card_image_of_injective _ a.inj, he, Nat.card_Ioo]

theorem rank_pos (a b : Row i) (j : Fin n) (h : 0 < a.rank j) : 0 < b.rank j := by
  by_contra! hz
  have e := b.inj ((Nat.eq_zero_of_le_zero hz).trans b.self.symm)
  subst j
  simp [a.self] at h

/-- Once a rank moves down numerically, no later selected rank can move up. -/
theorem exists_cut {a b : Row i} (h : Best k a b) :
    ∃ m ≤ k, ∀ j, a.rank j ≤ k → (a.rank j ≤ b.rank j ↔ a.rank j ≤ m) := by
  let S := univ.filter fun j => a.rank j ≤ k ∧ a.rank j ≤ b.rank j
  have hs : S.Nonempty := ⟨i, by simp [S, a.self]⟩
  obtain ⟨y, hy, he⟩ := exists_mem_eq_sup' hs a.rank
  have hm := (mem_filter.mp hy).2
  refine ⟨a.rank y, hm.1, ?_⟩
  intro j hj
  constructor
  · intro hu
    exact (le_sup' a.rank (show j ∈ S from mem_filter.mpr ⟨mem_univ _, hj, hu⟩)).trans he.le
  · intro hle
    rcases hle.eq_or_lt with heq | hlt
    · rw [a.inj heq]
      exact hm.2
    by_contra! hd
    -- Moving the larger rank to the earlier position improves *both*
    -- terms when their displacements have opposite signs in this order.
    have hi : j ≠ i := by rintro rfl; simp [a.self] at hd
    have hyi : y ≠ i := by rintro rfl; simp [a.self] at hlt
    have hjy : j ≠ y := by rintro rfl; omega
    have hp : (0 : ℚ) < a.rank j := by exact_mod_cast (show 0 < a.rank j by omega)
    have hq : (a.rank j : ℚ) < a.rank y := by exact_mod_cast hlt
    have hv : (b.rank j : ℚ) < a.rank j := by exact_mod_cast hd
    have hw : (a.rank y : ℚ) ≤ b.rank y := by exact_mod_cast hm.2
    have hsum : term k (a.rank j) (b.rank j) + term k (a.rank y) (b.rank y) <
        term k (a.rank j) (b.rank y) + term k (a.rank y) (b.rank j) := by
      have pos : 0 < a.rank j := by omega
      have posy : 0 < a.rank y := by omega
      simp only [term, pos, posy, hj, hm.1, and_self, if_true]
      rw [abs_of_nonpos (by linarith : (b.rank j : ℚ) - a.rank j ≤ 0),
        abs_of_nonneg (by linarith : 0 ≤ (b.rank y : ℚ) - a.rank y),
        abs_of_nonneg (by linarith : 0 ≤ (b.rank y : ℚ) - a.rank j),
        abs_of_nonpos (by linarith : (b.rank j : ℚ) - a.rank y ≤ 0)]
      have hs' := div_lt_div_of_pos_left
        (show (0 : ℚ) < b.rank j + (b.rank y : ℚ) by
          have : (0 : ℚ) ≤ b.rank j := Nat.cast_nonneg _
          linarith) hp hq
      simp only [add_div, sub_div, neg_div, div_self hp.ne', div_self (hp.trans hq).ne'] at hs' ⊢
      linarith
    exact (swap_improves h hi hyi hjy hsum).elim

/-- Count greater and smaller ranks to recover the entire selected prefix. -/
theorem best_form {a b : Row i} (h : Best k a b) :
    ∃ m ≤ k, err k a b = cost n k m := by
  obtain ⟨m, hm, cut⟩ := exists_cut h
  refine ⟨m, hm, ?_⟩
  rw [← candidate_cost k m a]
  apply sum_congr rfl
  intro x _
  by_cases hx : 0 < a.rank x ∧ a.rank x ≤ k
  · have hb := rank_pos a b x hx.1
    have hn := a.lt x
    have hs := b.lt x
    suffices he : b.rank x = assign n m (a.rank x) by
      exact congrArg (term k (a.rank x)) he
    rw [assign, if_neg hx.1.ne']
    split
    next hu =>
      have high := (cut x hx.2).mpr hu
      have he : (univ.filter fun y => b.rank x < b.rank y ∧ b.rank y < n) =
          univ.filter fun y => 0 < a.rank y ∧ a.rank y < a.rank x := by
        ext y
        simp only [mem_filter, mem_univ, true_and]
        constructor
        · intro hy
          have hp := rank_pos b a y (by omega)
          refine ⟨hp, ?_⟩
          rcases lt_trichotomy (a.rank y) (a.rank x) with lt | eq | gt
          · exact lt
          · rw [a.inj eq] at hy; omega
          · have := (extreme h hx.1 hx.2 gt).1 high
            omega
        · intro hy
          have hyk : a.rank y ≤ k := by omega
          exact ⟨(extreme h hy.1 hyk hy.2).1 ((cut y hyk).mpr (by omega)), b.lt y⟩
      have hh := congrArg Finset.card he
      rw [interval_count b _ _ le_rfl, interval_count a _ _ hn.le] at hh
      omega
    next hu =>
      have low : b.rank x < a.rank x := by have := cut x hx.2; omega
      have he : (univ.filter fun y => 0 < b.rank y ∧ b.rank y < b.rank x) =
          univ.filter fun y => m < a.rank y ∧ a.rank y < a.rank x := by
        ext y
        simp only [mem_filter, mem_univ, true_and]
        constructor
        · intro hy
          have hp := rank_pos b a y hy.1
          rcases lt_trichotomy (a.rank y) (a.rank x) with lt | eq | gt
          · have hyk : a.rank y ≤ k := by omega
            have := (extreme h hp hyk lt).1
            have := cut y hyk
            omega
          · rw [a.inj eq] at hy; omega
          · have := (extreme h hx.1 hx.2 gt).2 low
            omega
        · intro hy
          have hyk : a.rank y ≤ k := by omega
          have hp : 0 < a.rank y := by omega
          have := cut y hyk
          exact ⟨rank_pos a b y hp, (extreme h hp hyk hy.2).2 (by omega)⟩
      have hh := congrArg Finset.card he
      rw [interval_count b _ _ hs.le, interval_count a _ _ hn.le] at hh
      omega
  · simp only [term, if_neg hx]

/-- P1. The maximum over k+1 cuts equals the maximum over all rank rows. -/
theorem normalization (k : ℕ) (a : Row i) :
    (∀ b, err k a b ≤ theoretical n k) ∧ (∃ b, err k a b = theoretical n k) := by
  constructor
  · intro c
    obtain ⟨b, hb⟩ := exists_best k a
    obtain ⟨m, hm, he⟩ := best_form hb
    exact (hb c).trans (he.le.trans (le_sup' (cost n k) (mem_range.mpr (by omega))))
  · obtain ⟨m, _, hm⟩ := exists_mem_eq_sup'
      (show (range (k+1)).Nonempty from ⟨0, by simp⟩) (cost n k)
    exact ⟨candidate m a, (candidate_cost k m a).trans hm.symm⟩

end MRRE
