import MRRE.Maximum

namespace MRRE
open Finset TNC
variable {n k : ℕ} {i : Fin n}

inductive Normalization
  | theoretical
  | paper

def paper (n k : ℕ) : ℚ :=
  ∑ r ∈ Icc 1 k, |(n : ℚ) + 1 - 2*r| / r

def divisor (mode : Normalization) (n k : ℕ) : ℚ :=
  match mode with
  | .theoretical => theoretical n k
  | .paper => paper n k

def quality (mode : Normalization) (k : ℕ) (a b : Row i) : ℚ :=
  let d := divisor mode n k
  if d = 0 then 1 else 1 - err k a b / d

abbrev Rows (n : ℕ) := (i : Fin n) → Row i

def score (mode : Normalization) (k : ℕ) (a b : Rows n) : ℚ :=
  mean fun i => quality mode k (a i) (b i)

/-- The projected list selects false neighbors. The original selects missing ones. -/
def pair (mode : Normalization) (k : ℕ) (X Y : Rows n) :=
  (score mode k Y X, score mode k X Y)

def byIndex {D : Type} [LinearOrder D] (X : Matrix n D) : Rows n :=
  fun i => ranks X i (Equiv.refl _)

theorem err_nonneg (k : ℕ) (a b : Row i) : 0 ≤ err k a b :=
  sum_nonneg fun _ _ => term_nonneg _ _ _

theorem paper_pos (hk : 0 < k) (hn : k < n) : 0 < paper n k := by
  apply sum_pos' (fun r _ => div_nonneg (abs_nonneg _) (Nat.cast_nonneg _))
  refine ⟨1, mem_Icc.mpr ⟨le_rfl, hk⟩, ?_⟩
  have hp : (1 : ℚ) < n := by exact_mod_cast (show 1 < n by omega)
  rw [Nat.cast_one, div_one]
  exact abs_pos.mpr (by linarith)

theorem theoretical_pos (hk : 0 < k) (hn : 2 < n) :
    0 < theoretical n k := by
  have hc : 0 < cost n k 1 := by
    apply sum_pos' (fun r _ => term_nonneg _ _ _)
    refine ⟨1, mem_range.mpr (by omega), ?_⟩
    simp only [term, assign, if_neg (show (1 : ℕ) ≠ 0 by decide), le_refl,
      if_true, Nat.zero_lt_one, and_self, show 1 ≤ k by omega, Nat.cast_one, div_one]
    exact abs_pos.mpr (sub_ne_zero.mpr (by exact_mod_cast (show n - 1 ≠ 1 by omega)))
  exact hc.trans_le (le_sup' (cost n k) (mem_range.mpr (by omega)))

theorem two_rows : theoretical 2 1 = 0 := by decide +kernel

theorem divisor_nonneg (mode : Normalization) (hk : 0 < k) (hn : k < n) :
    0 ≤ divisor mode n k := by
  cases mode with
  | paper => exact (paper_pos hk hn).le
  | theoretical =>
    have i : Fin n := ⟨0, by omega⟩
    let a := byIndex (n := n) (fun _ _ => (0 : ℕ)) i
    exact (err_nonneg k a a).trans ((normalization k a).1 a)

theorem quality_le (mode : Normalization) (hk : 0 < k) (hn : k < n)
    (a b : Row i) : quality mode k a b ≤ 1 := by
  unfold quality
  dsimp only
  split
  · exact le_rfl
  · exact sub_le_self _ (div_nonneg (err_nonneg _ _ _) (divisor_nonneg mode hk hn))

theorem local_bounds (hk : 0 < k) (hn : k < n) (a b : Row i) :
    0 ≤ quality .theoretical k a b ∧ quality .theoretical k a b ≤ 1 := by
  refine ⟨?_, quality_le _ hk hn a b⟩
  simp only [quality, divisor]
  split
  · exact zero_le_one
  next hd =>
    have h := div_le_div_of_nonneg_right ((normalization k a).1 b)
      (divisor_nonneg .theoretical hk hn)
    change err k a b / theoretical n k ≤ theoretical n k / theoretical n k at h
    rw [div_self hd] at h
    exact sub_nonneg.mpr h

/-- P2. For the theoretical normalization, each direction is bounded. -/
theorem boundedness (hk : 0 < k) (hn : k < n) (a b : Rows n) :
    (∀ i, 0 ≤ quality .theoretical k (a i) (b i) ∧ quality .theoretical k (a i) (b i) ≤ 1) ∧
    (0 ≤ score .theoretical k a b ∧ score .theoretical k a b ≤ 1) := by
  letI : Nonempty (Fin n) := ⟨⟨0, by omega⟩⟩
  have h := fun j => local_bounds hk hn (a j) (b j)
  exact ⟨h, mean_bounds h⟩

def Agree (k : ℕ) (a b : Row i) := ∀ j, j ∈ top k a → a.rank j = b.rank j

theorem agree_symm (h : k < n) {a b : Row i} (ha : Agree k a b) : Agree k b a := by
  intro j hj
  rw [mem_top] at hj
  have hm : b.rank j ∈ univ.image a.rank := by rw [a.image, mem_range]; omega
  obtain ⟨l, _, hl⟩ := mem_image.mp hm
  have he := ha l ((mem_top a l).mpr (by omega))
  have := b.inj (he.symm.trans hl)
  subst l
  exact he.symm

theorem zero_iff (k : ℕ) (a b : Row i) : err k a b = 0 ↔ Agree k a b := by
  rw [err, sum_eq_zero_iff_of_nonneg (fun _ _ => term_nonneg _ _ _)]
  constructor
  · intro h j hj
    have hh := h j (mem_univ j)
    rw [mem_top] at hj
    have hp : (a.rank j : ℚ) ≠ 0 := by exact_mod_cast hj.1.ne'
    rw [term, if_pos hj, div_eq_zero_iff, or_iff_left hp, abs_eq_zero, sub_eq_zero] at hh
    exact_mod_cast hh.symm
  · intro h j _
    unfold term
    split
    next hj => simp [h j ((mem_top a j).mpr hj)]
    · rfl

theorem local_perfect (mode : Normalization) (hk : 0 < k) (hn : k < n) (a b : Row i) :
    quality mode k a b = 1 ↔ Agree k a b := by
  rw [← zero_iff]
  have hz : divisor mode n k = 0 → err k a b = 0 := by
    intro hd
    cases mode with
    | theoretical => exact le_antisymm (((normalization k a).1 b).trans hd.le) (err_nonneg _ _ _)
    | paper => exact ((paper_pos hk hn).ne' hd).elim
  simp only [quality]
  split
  next hd => simp [hz hd]
  next hd => rw [sub_eq_self, div_eq_zero_iff, or_iff_left hd]

/-- P3. A perfect score means agreement of identities at every selected position. -/
theorem perfect (mode : Normalization) (hk : 0 < k) (hn : k < n) (a b : Rows n) :
    score mode k a b = 1 ↔ ∀ i, Agree k (a i) (b i) := by
  letI : Nonempty (Fin n) := ⟨⟨0, by omega⟩⟩
  rw [score, mean_perfect (fun i => quality_le mode hk hn (a i) (b i))]
  exact forall_congr' fun i => local_perfect mode hk hn (a i) (b i)

theorem perfect_both (mode : Normalization) (hk : 0 < k) (hn : k < n) (a b : Rows n) :
    score mode k a b = 1 ↔ score mode k b a = 1 := by
  rw [perfect mode hk hn, perfect mode hk hn]
  exact ⟨fun h i => agree_symm hn (h i), fun h i => agree_symm hn (h i)⟩

/-- P4. Exchanging the inputs swaps the two preservation scores. -/
theorem duality (mode : Normalization) (k : ℕ) (X Y : Rows n) :
    pair mode k Y X = (pair mode k X Y).swap := rfl

/-- Express P5 directly in terms of two selected contributions. -/
theorem earlier_costs_more {r l s t : ℕ} (hr : 0 < r) (hl : r < l) (hk : l ≤ k)
    (hd : 0 < |(s : ℚ) - r|) (eq : |(s : ℚ) - r| = |(t : ℚ) - l|) :
    term k l t < term k r s := by
  rw [term, term, if_pos (by omega), if_pos (by omega), ← eq]
  exact div_lt_div_of_pos_left hd (by exact_mod_cast hr) (by exact_mod_cast hl)

end MRRE
