import NH.Score

/-! P3. Average over all permutations of the labels on a fixed neighbor graph. -/
namespace NH
open Finset TNC
open LCMC (Rows Domain top_size candidates)
variable {n k : ℕ} {i : Fin n} {C : Type} [DecidableEq C]

def baseline (L : Fin n → C) : ℚ :=
  (∑ c ∈ univ.image L, ((members L c).card : ℚ) * ↑((members L c).card - 1)) /
    ((n : ℚ) * ↑(n - 1 : ℕ))

def shuffled (k : ℕ) (L : Fin n → C) (Y : Rows n) :=
  mean fun p : Priority n => globalScore k (L ∘ p) Y

private theorem all_neighbors (hn : 1 < n) (a : Row i) :
    top (n - 1) a = univ.erase i := by
  apply eq_of_subset_of_card_le (candidates _ _)
  rw [card_erase_of_mem (mem_univ i), card_univ, Fintype.card_fin,
    top_size (show Domain n (n - 1) from ⟨by omega, by omega⟩)]

theorem full_row (hn : 1 < n) (L : Fin n → C) (a : Row i) :
    fraction (n - 1) L a = (↑((members L (L i)).card - 1) : ℚ) / ↑(n - 1 : ℕ) := by
  have he : hits (n - 1) L a = (members L (L i)).erase i := by
    ext j
    simp [hits, all_neighbors hn, members, and_comm]
  rw [fraction, he, card_erase_of_mem (by simp [members])]

/-- Group the number of ordered same-class pairs by their common label. -/
theorem full (hn : 1 < n) (L : Fin n → C) (Y : Rows n) :
    globalScore (n - 1) L Y = baseline L := by
  have group := sum_fiberwise_of_maps_to'
    (show ∀ i ∈ univ, L i ∈ univ.image L from fun i hi => mem_image_of_mem L hi)
    (fun c => (↑((members L c).card - 1) : ℚ))
  simp only [sum_const, nsmul_eq_mul] at group
  unfold globalScore mean baseline
  simp only [full_row hn, Fintype.card_fin, div_eq_mul_inv, ← sum_mul]
  rw [← group]
  unfold members
  rw [mul_inv_rev]
  ring

private theorem permuted_full (hn : 1 < n) (L : Fin n → C) (Y : Rows n) (p : Priority n) :
    globalScore (n - 1) (L ∘ p) Y = globalScore (n - 1) L Y := by
  unfold globalScore mean
  congr 1
  apply Fintype.sum_equiv p
  intro i
  have he : (members (L ∘ p) ((L ∘ p) i)).card = (members L (L (p i))).card := by
    apply card_equiv p
    intro j
    simp [members]
  rw [full_row hn, full_row hn, he]

private def edge (L : Fin n → C) (i j : Fin n) : ℚ := if L j = L i then 1 else 0

/-- Swap two candidate positions in every permutation while fixing the anchor. -/
private theorem exchange (L : Fin n → C) {j l : Fin n} (hj : j ≠ i) (hl : l ≠ i) :
    (∑ p : Priority n, edge (L ∘ p) i j) = ∑ p : Priority n, edge (L ∘ p) i l := by
  apply Fintype.sum_equiv (Equiv.mulRight (Equiv.swap j l))
  intro p
  change edge (L ∘ p) i j = edge (L ∘ (p * Equiv.swap j l)) i l
  simp only [edge, Function.comp_apply, Equiv.Perm.mul_apply, Equiv.swap_apply_right,
    Equiv.swap_apply_of_ne_of_ne hj.symm hl.symm]

private theorem hit_sum (k : ℕ) (L : Fin n → C) (a : Row i) :
    ((hits k L a).card : ℚ) = ∑ j ∈ top k a, edge L i j := by
  unfold edge hits
  rw [← sum_filter, sum_const, nsmul_eq_mul, mul_one]

private theorem row_total (h : Domain n k) (L : Fin n → C) (a : Row i)
    {l : Fin n} (hl : l ≠ i) :
    (∑ p : Priority n, fraction k (L ∘ p) a) = ∑ p : Priority n, edge (L ∘ p) i l := by
  have hk : (0 : ℚ) < k := by exact_mod_cast h.pos
  simp only [fraction, hit_sum, div_eq_mul_inv, ← sum_mul]
  rw [sum_comm]
  have he : (∑ j ∈ top k a, ∑ p : Priority n, edge (L ∘ p) i j) =
      ∑ _j ∈ top k a, ∑ p : Priority n, edge (L ∘ p) i l := by
    apply sum_congr rfl
    intro j hj
    exact exchange L (mem_erase.mp (candidates k a hj)).1 hl
  rw [he, sum_const, top_size h, nsmul_eq_mul, mul_comm, ← mul_assoc, inv_mul_cancel₀ hk.ne', one_mul]

/-- Uniform shuffling gives exactly the full-neighborhood score for every valid k. -/
theorem shuffled_eq_full (h : Domain n k) (L : Fin n → C) (Y : Rows n) :
    shuffled k L Y = globalScore (n - 1) L Y := by
  have hn := lt_of_le_of_lt h.pos h.lt
  have hf : Domain n (n - 1) := ⟨by omega, by omega⟩
  have same : shuffled k L Y = shuffled (n - 1) L Y := by
    unfold shuffled globalScore mean
    simp only [div_eq_mul_inv, ← sum_mul]
    congr 2
    rw [sum_comm, sum_comm (s := (univ : Finset (Priority n)))]
    apply sum_congr rfl
    intro i _
    obtain ⟨l, hl⟩ := card_pos.mp (show 0 < (top k (Y i)).card by rw [top_size h]; exact h.pos)
    have hli := (mem_erase.mp (candidates k (Y i) hl)).1
    exact (row_total h L (Y i) hli).trans (row_total hf L (Y i) hli).symm
  rw [same, shuffled]
  simp only [permuted_full hn, mean_const]

theorem chance (h : Domain n k) (L : Fin n → C) (Y : Rows n) :
    shuffled k L Y = baseline L :=
  (shuffled_eq_full h L Y).trans (full (lt_of_le_of_lt h.pos h.lt) L Y)

end NH
