import ND.Extremum

/-! P2. Exact scaling under replication without cross-copy neighbor edges. -/
namespace ND
open Finset TNC
open LCMC (Rows)
variable {n m k : ℕ}

abbrev atCopy (a : Fin m) (i : Fin n) : Fin (m * n) := finProdFinEquiv (a, i)

/-- The selected top-k lists replicate within each copy, with no cross edges.
Membership suffices. Ranks within the lists need not agree. -/
def Copies (k : ℕ) (X : Rows n) (Z : Rows (m * n)) :=
  ∀ (a b : Fin m) (i j : Fin n),
    atCopy b j ∈ top k (Z (atCopy a i)) ↔ a = b ∧ j ∈ top k (X i)

private theorem copy_edge (mode : Mode) {X : Rows n} {Z : Rows (m * n)}
    (h : Copies k X Z) (a b : Fin m) (i j : Fin n) :
    atCopy b j ∈ neighbors mode k Z (atCopy a i) ↔ a = b ∧ j ∈ neighbors mode k X i := by
  cases mode
  · exact h a b i j
  · simp only [neighbors, mem_union, mem_filter, mem_univ, true_and, h a b i j, h b a j i]
    rw [eq_comm (a := b), and_or_left]

private theorem copy_entry (mode : Mode) {X : Rows n} {Z : Rows (m * n)}
    (h : Copies k X Z) (a b : Fin m) (i j : Fin n) :
    similarity mode k Z (atCopy a i) (atCopy b j) =
      if a = b then similarity mode k X i j else 0 := by
  have he : atCopy a i = atCopy b j ↔ a = b ∧ i = j := by
    simp [atCopy]
  have hc : (neighbors mode k Z (atCopy a i) ∩ neighbors mode k Z (atCopy b j)).card =
      if a = b then (neighbors mode k X i ∩ neighbors mode k X j).card else 0 := by
    by_cases hab : a = b
    · subst b
      rw [if_pos rfl]
      symm
      apply card_bij (fun l _ => atCopy a l)
      · intro l hl
        simp only [mem_inter, copy_edge mode h, true_and]
        exact mem_inter.mp hl
      · intro l _ r _ hl
        exact (Prod.mk.inj (finProdFinEquiv.injective hl)).2
      · intro r hr
        obtain ⟨⟨c, l⟩, rfl⟩ := finProdFinEquiv.surjective r
        change atCopy c l ∈ _ at hr
        rw [mem_inter, copy_edge mode h, copy_edge mode h] at hr
        exact ⟨l, mem_inter.mpr ⟨hr.1.2, hr.2.2⟩, by rw [hr.1.1]⟩
    · rw [if_neg hab, card_eq_zero, ← not_nonempty_iff_eq_empty]
      rintro ⟨r, hr⟩
      obtain ⟨⟨c, l⟩, rfl⟩ := finProdFinEquiv.surjective r
      change atCopy c l ∈ _ at hr
      rw [mem_inter, copy_edge mode h, copy_edge mode h] at hr
      exact hab (hr.1.1.trans hr.2.1.symm)
  simp only [similarity, counts, he, hc]
  by_cases hab : a = b <;> simp [hab]

private theorem copy_energy (mode : Mode) {X Y : Rows n} {Z W : Rows (m * n)}
    (hx : Copies k X Z) (hy : Copies k Y W) :
    energy (similarity mode k Z) (similarity mode k W) =
      m * energy (similarity mode k X) (similarity mode k Y) := by
  have split (f : Fin (m * n) → ℚ) :
      ∑ i, f i = ∑ a : Fin m, ∑ i : Fin n, f (atCopy a i) := by
    rw [← Fintype.sum_prod_type (fun z : Fin m × Fin n => f (finProdFinEquiv z))]
    exact (Fintype.sum_equiv finProdFinEquiv _ f (fun _ => rfl)).symm
  unfold energy
  rw [split]
  simp_rw [split (fun j => _)]
  have row (a : Fin m) (i : Fin n) :
      (∑ b : Fin m, ∑ j : Fin n, (max (similarity mode k Z (atCopy a i) (atCopy b j) -
        similarity mode k W (atCopy a i) (atCopy b j)) 0) ^ 2) =
      ∑ j, (max (similarity mode k X i j - similarity mode k Y i j) 0) ^ 2 := by
    rw [sum_comm]
    apply sum_congr rfl
    intro j _
    rw [sum_eq_single a]
    · simp [copy_entry mode hx, copy_entry mode hy]
    · intro b _ hba
      simp [copy_entry mode hx, copy_entry mode hy, hba.symm]
    · simp
  simp only [row, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]

theorem replication (mode : Mode) {X Y : Rows n} {Z W : Rows (m * n)}
    (hx : Copies k X Z) (hy : Copies k Y W) :
    score mode k Z W = Real.sqrt (m : ℝ) * score mode k X Y := by
  unfold score squared
  rw [copy_energy mode hx hy, copy_energy mode hy hx, ← mul_max_of_nonneg _ _ (Nat.cast_nonneg m),
    Rat.cast_mul, Rat.cast_natCast, Real.sqrt_mul (Nat.cast_nonneg _)]

end ND
