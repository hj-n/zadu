import ND.Bounds

/-! A sharp bound for one neighbor with symmetric distances and index ties. -/
namespace ND
open Finset TNC
open LCMC (Rows Domain candidates top_size byIndex)
variable {n : ℕ} {D : Type} [LinearOrder D] {d : Matrix n D}
variable {i j l r : Fin n}

def SymmDist (d : Matrix n D) := ∀ i j, d i j = d j i

/-- On edges incident to i, the second key i+j orders candidates by row ID. -/
def weight (d : Matrix n D) (i j : Fin n) := toLex (d i j, i.val + j.val)

theorem first_iff (hji : j ≠ i) :
    j ∈ top 1 (byIndex d i) ↔ ∀ l, l ≠ i → l ≠ j →
      d i j < d i l ∨ d i j = d i l ∧ j < l := by
  let p : Priority n := Equiv.refl _
  have he : j ∈ top 1 (byIndex d i) ↔ earlier d i p j = ∅ := by
    rw [mem_top, ← card_eq_zero]
    change 0 < position d i p j ∧ position d i p j ≤ 1 ↔ _
    rw [position, if_neg hji]
    omega
  rw [he, ← not_nonempty_iff_eq_empty]
  constructor
  · intro hn l hli hlj
    have hh : ¬ key d i p l < key d i p j :=
      fun hl => hn ⟨l, (mem_earlier d i p j l).mpr ⟨hli, hl⟩⟩
    simp only [key, p, Equiv.refl_apply, Prod.Lex.toLex_lt_toLex] at hh
    rcases lt_trichotomy (d i j) (d i l) with ht | ht | ht
    · exact Or.inl ht
    · exact Or.inr ⟨ht, lt_of_le_of_ne (le_of_not_gt fun h => hh (.inr ⟨ht.symm, h⟩)) hlj.symm⟩
    · exact (hh (.inl ht)).elim
  · rintro h ⟨l, hl⟩
    obtain ⟨hli, hlt⟩ := (mem_earlier d i p j l).mp hl
    have hlj : l ≠ j := by rintro rfl; exact lt_irrefl _ hlt
    apply (not_lt_of_ge (le_of_lt hlt))
    simpa only [key, p, Equiv.refl_apply, Prod.Lex.toLex_lt_toLex] using h l hli hlj

abbrev unionRow (X : Rows n) := neighbors .undirected 1 X

theorem union_iff {X : Rows n} :
    j ∈ unionRow X i ↔ j ∈ top 1 (X i) ∨ i ∈ top 1 (X j) := by
  simp [unionRow, neighbors]

theorem flip {X : Rows n} (h : j ∈ unionRow X i) : i ∈ unionRow X j :=
  union_iff.mpr (union_iff.mp h).symm

theorem distinct {X : Rows n} (h : j ∈ unionRow X i) : j ≠ i := by
  rintro rfl
  exact no_self _ _ _ _ h

theorem in_union (mode : Mode) (X : Rows n) (i : Fin n) :
    neighbors mode 1 X i ⊆ unionRow X i := by
  cases mode
  · exact subset_union_left
  · exact Subset.rfl

omit [LinearOrder D] in
private theorem w_symm (hd : SymmDist d) (i j : Fin n) : weight d i j = weight d j i := by
  simp only [weight, hd i j, Nat.add_comm i.val]

private theorem shorter (h : j ∈ top 1 (byIndex d i)) (hli : l ≠ i) (hlj : l ≠ j) :
    weight d i j < weight d i l := by
  have hj := (mem_erase.mp (candidates 1 _ h)).1
  simpa only [weight, Prod.Lex.toLex_lt_toLex, Nat.add_lt_add_iff_left, Fin.lt_def]
    using (first_iff hj).mp h l hli hlj

/-- Every cycle edge would be shorter than at least one adjacent edge. -/
private theorem step (hd : SymmDist d) (h : j ∈ unionRow (byIndex d) i)
    (hli : l ≠ i) (hlj : l ≠ j) (hri : r ≠ i) (hrj : r ≠ j) :
    weight d i j < weight d l i ∨ weight d i j < weight d j r := by
  rcases union_iff.mp h with h | h
  · rw [w_symm hd l i]
    exact .inl (shorter h hli hlj)
  · rw [w_symm hd i j]
    exact .inr (shorter h hrj hri)

private theorem no_peak {α : Type} [LinearOrder α] {a b c e : α}
    (h₁ : a < e ∨ a < b) (h₂ : b < a ∨ b < c)
    (h₃ : c < b ∨ c < e) (h₄ : e < c ∨ e < a) : False := by
  let m := max (max a b) (max c e)
  have ha : a ≤ m := (le_max_left a b).trans (le_max_left _ _)
  have hb : b ≤ m := (le_max_right a b).trans (le_max_left _ _)
  have hc : c ≤ m := (le_max_left c e).trans (le_max_right _ _)
  have he : e ≤ m := (le_max_right c e).trans (le_max_right _ _)
  exact lt_irrefl m (max_lt
    (max_lt (h₁.elim (·.trans_le he) (·.trans_le hb)) (h₂.elim (·.trans_le ha) (·.trans_le hc)))
    (max_lt (h₃.elim (·.trans_le hb) (·.trans_le he)) (h₄.elim (·.trans_le hc) (·.trans_le ha))))

private theorem triangle (hd : SymmDist d) (a : j ∈ unionRow (byIndex d) i)
    (b : l ∈ unionRow (byIndex d) j) (c : i ∈ unionRow (byIndex d) l) : False := by
  have h₁ := step hd a (distinct c).symm (distinct b) (distinct c).symm (distinct b)
  have h₂ := step hd b (distinct a).symm (distinct c) (distinct a).symm (distinct c)
  have h₃ := step hd c (distinct b).symm (distinct a) (distinct b).symm (distinct a)
  rcases h₁ with hac | hab
  · have hcb := h₃.resolve_right (not_lt.mpr hac.le)
    exact (h₂.elim (not_lt.mpr (hac.trans hcb).le) (not_lt.mpr hcb.le))
  · have hbc := h₂.resolve_left (not_lt.mpr hab.le)
    exact (h₃.elim (not_lt.mpr hbc.le) (not_lt.mpr (hab.trans hbc).le))

private theorem common_le_one (hd : SymmDist d) (hij : i ≠ j) :
    (unionRow (byIndex d) i ∩ unionRow (byIndex d) j).card ≤ 1 := by
  apply card_le_one.mpr
  intro l hl r hr
  by_contra hlr
  obtain ⟨a, b⟩ := mem_inter.mp hl
  obtain ⟨c, e⟩ := mem_inter.mp hr
  have h₁ := step hd a (distinct c) (Ne.symm hlr) hij.symm (distinct b).symm
  have h₂ := step hd (flip b) (distinct a).symm hij (Ne.symm hlr) (distinct e)
  have h₃ := step hd e (distinct b) hlr hij (distinct c).symm
  have h₄ := step hd (flip c) (distinct e).symm hij.symm hlr (distinct a)
  exact no_peak h₁ h₂ h₃ h₄

private def support (X : Rows n) (i : Fin n) :=
  univ.filter fun j => 0 < counts .undirected 1 X i j

private theorem adjacent (hd : SymmDist d) (i : Fin n) :
    (support (byIndex d) i).card + (unionRow (byIndex d) i).card ≤ n - 1 := by
  let X := byIndex d
  have sep : Disjoint (support X i) (unionRow X i) := by
    apply disjoint_left.mpr
    intro j hj hji
    have hc := (mem_filter.mp hj).2
    rw [counts, if_neg (distinct hji).symm] at hc
    obtain ⟨l, hl⟩ := card_pos.mp hc
    exact triangle hd hji (mem_inter.mp hl).2 (flip (mem_inter.mp hl).1)
  have sub : support X i ∪ unionRow X i ⊆ univ.erase i := by
    intro j hj
    refine mem_erase.mpr ⟨?_, mem_univ _⟩
    rcases mem_union.mp hj with h | h
    · rintro rfl
      simp [support, counts] at h
    · exact distinct h
  have ht := card_le_card sub
  rw [card_union_of_disjoint sep, card_erase_of_mem (mem_univ i), card_univ, Fintype.card_fin] at ht
  exact ht

/-- Count a fixed row by its possible two-step paths. Every other row loses
at least its degree in possible partners, since triangles are impossible. -/
private theorem support_bound (hd : SymmDist d) (hn : 1 < n) :
    (∑ i, (support (byIndex d) i).card) ≤ (n - 1) * (n - 2) := by
  let X := byIndex d
  let i : Fin n := ⟨1, hn⟩
  let deg := fun j => (unionRow X j).card
  let s := fun j => (support X j).card
  have hdeg (j : Fin n) : 1 ≤ deg j :=
    (top_size (show Domain n 1 from ⟨by decide, hn⟩) (X j)).symm.le.trans
      (card_le_card (contains_top .undirected 1 X j))
  have sub : support X i ⊆ (unionRow X i).biUnion (fun j => (unionRow X j).erase i) := by
    intro r hr
    have hh := (mem_filter.mp hr).2
    have hir : i ≠ r := by rintro rfl; simp [counts] at hh
    rw [counts, if_neg hir] at hh
    obtain ⟨j, hj⟩ := card_pos.mp hh
    exact mem_biUnion.mpr ⟨j, (mem_inter.mp hj).1,
      mem_erase.mpr ⟨hir.symm, flip (mem_inter.mp hj).2⟩⟩
  have row : s i ≤ ∑ j ∈ univ.erase i, (deg j - 1) := by
    refine ((card_le_card sub).trans card_biUnion_le).trans ?_
    have hs : unionRow X i ⊆ univ.erase i := fun j hj => mem_erase.mpr ⟨distinct hj, mem_univ _⟩
    apply le_trans _ (sum_le_sum_of_subset hs)
    exact sum_le_sum fun j hj => (card_erase_of_mem (flip hj)).le
  have htotal : ∑ j ∈ univ.erase i, (s j + (deg j - 1)) ≤
      ∑ _j ∈ univ.erase i, (n - 2) := by
    apply sum_le_sum
    intro j _
    have hu : s j + deg j ≤ n - 1 := adjacent hd j
    have := hdeg j
    omega
  rw [sum_add_distrib, sum_const, smul_eq_mul, card_erase_of_mem (mem_univ i),
    card_univ, Fintype.card_fin] at htotal
  change (∑ j, s j) ≤ _
  rw [← sum_erase_add _ _ (mem_univ i)]
  exact (Nat.add_le_add_left row _).trans htotal

def oneSq (n : ℕ) := (n - 1) * (n - 2)

private theorem one_energy (mode : Mode) (hd : SymmDist d) (hn : 1 < n) (Y : Rows n) :
    energy (similarity mode 1 (byIndex d)) (similarity mode 1 Y) ≤ (oneSq n : ℚ) := by
  let X := byIndex d
  have hc (i j : Fin n) : counts mode 1 X i j ≤ counts .undirected 1 X i j ∧
      counts .undirected 1 X i j ≤ 1 := by
    unfold counts
    by_cases h : i = j
    · simp [h]
    simp only [if_neg h]
    exact ⟨card_le_card (inter_subset_inter (in_union mode X i) (in_union mode X j)),
      common_le_one hd h⟩
  calc
    _ ≤ ∑ i, ((support X i).card : ℚ) := by
      apply sum_le_sum
      intro i _
      rw [support, ← sum_boole]
      apply sum_le_sum
      intro j _
      have h := hc i j
      change max (similarity mode 1 X i j - similarity mode 1 Y i j) 0 ^ 2 ≤ _
      simp only [similarity, Nat.cast_one, div_one]
      split
      · have hu : (counts mode 1 X i j : ℚ) ≤ 1 := by exact_mod_cast h.1.trans h.2
        have hp : (0 : ℚ) ≤ counts mode 1 Y i j := Nat.cast_nonneg _
        exact pow_le_one₀ (le_max_right _ _) (max_le (by linarith) zero_le_one)
      · have he : counts mode 1 X i j = 0 := by omega
        simp [he]
    _ ≤ _ := by exact_mod_cast support_bound hd hn

/-- Sharp at k = 1 for symmetric distances, with ascending index to break ties. -/
theorem one_upper {E : Type} [LinearOrder E] {e : Matrix n E} (mode : Mode)
    (hn : 1 < n) (hd : SymmDist d) (he : SymmDist e) :
    score mode 1 (byIndex d) (byIndex e) ≤ Real.sqrt (oneSq n : ℝ) := by
  apply Real.sqrt_le_sqrt
  have hh := (Rat.cast_le (K := ℝ)).mpr (max_le (one_energy mode hd hn (byIndex e))
    (one_energy mode he hn (byIndex d)))
  rwa [Rat.cast_natCast] at hh

end ND
