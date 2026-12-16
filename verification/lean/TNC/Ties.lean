import TNC.Order

namespace TNC
open Finset
variable {n k : ℕ} {D E : Type} [LinearOrder D] [LinearOrder E]

def NoTies (X : Matrix n D) :=
  ∀ i j l, j ≠ i → l ≠ i → X i j = X i l → j = l

def relabel (X : Matrix n D) (e : Priority n) : Matrix n D :=
  fun i j => X (e i) (e j)

/-- An order of new IDs becomes an order of the original IDs by composing
with the inverse renaming. Apply this same map in both spaces. -/
theorem rank_relabel (X : Matrix n D) (e p : Priority n) (i j : Fin n) :
    (ranks (relabel X e) i p).rank j =
    (ranks X (e i) (p * e.symm)).rank (e j) := by
  simp only [ranks, position, e.apply_eq_iff_eq]
  congr 2
  apply card_equiv e
  intro l
  simp only [mem_earlier, key, relabel, Equiv.Perm.mul_apply, e.symm_apply_apply,
    Ne, e.apply_eq_iff_eq]

theorem local_relabel (k : ℕ) (X : Matrix n D) (Y : Matrix n E)
    (e p : Priority n) (i : Fin n) :
    localScore k (ranks (relabel X e) i p) (ranks (relabel Y e) i p) =
    localScore k (ranks X (e i) (p * e.symm)) (ranks Y (e i) (p * e.symm)) := by
  have he : penalty k (ranks (relabel X e) i p) (ranks (relabel Y e) i p) =
      penalty k (ranks X (e i) (p * e.symm)) (ranks Y (e i) (p * e.symm)) := by
    apply sum_equiv e
    · intro j
      simp only [mem_top, rank_relabel]
    · intro j _
      rw [rank_relabel]
  rw [localScore, localScore, he]

theorem mean_relabel (k : ℕ) (X : Matrix n D) (Y : Matrix n E)
    (e : Priority n) (i : Fin n) :
    rowMean k (resolve (relabel X e) id) (resolve (relabel Y e) id) i =
    rowMean k (resolve X id) (resolve Y id) (e i) := by
  unfold rowMean mean
  congr 1
  exact Fintype.sum_equiv (Equiv.mulRight e.symm) _ _ fun p => local_relabel k X Y e p i

theorem score_relabel (k : ℕ) (X : Matrix n D) (Y : Matrix n E) (e : Priority n) :
    score k (resolve (relabel X e) id) (resolve (relabel Y e) id) =
    score k (resolve X id) (resolve Y id) := by
  unfold score mean
  congr 1
  exact Fintype.sum_equiv e _ _ fun i => mean_relabel k X Y e i

theorem expected_relabel (k : ℕ) (X : Matrix n D) (Y : Matrix n E) (e : Priority n) :
    expected k (relabel X e) (relabel Y e) = expected k X Y :=
  Prod.ext (score_relabel k X Y e) (score_relabel k Y X e)

theorem expected_identity (h : Valid n k) (X : Matrix n D) :
    expected k X X = (1, 1) := by
  have eq := (perfect h (resolve X id) (resolve X id)).mpr (fun _ _ => rfl)
  exact Prod.ext eq eq

theorem priority_independent {X : Matrix n D} (h : NoTies X)
    (i : Fin n) (p q : Priority n) : ranks X i p = ranks X i q := by
  suffices he : position X i p = position X i q by
    unfold ranks
    congr
  funext j
  unfold position
  split
  · rfl
  next hj =>
    suffices he : earlier X i p j = earlier X i q j by rw [he]
    ext l
    by_cases hl : l = i
    · simp [hl]
    by_cases he : X i l = X i j
    · have hlj := h i l j hl hj he
      simp [hlj]
    · simp [key, Prod.Lex.toLex_lt_toLex, he]

theorem fixed_score {X : Matrix n D} {Y : Matrix n E} (k : ℕ)
    (hx : NoTies X) (hy : NoTies Y) :
    score k (resolve X id) (resolve Y id) =
    score k (resolve X (fun _ : Unit => Equiv.refl _))
      (resolve Y (fun _ : Unit => Equiv.refl _)) := by
  apply congrArg mean
  funext i
  simp only [rowMean, resolve, id_eq]
  have hx' : ∀ p, ranks X i p = ranks X i (Equiv.refl _) :=
    fun p => priority_independent hx i p _
  have hy' : ∀ p, ranks Y i p = ranks Y i (Equiv.refl _) :=
    fun p => priority_independent hy i p _
  simp only [hx', hy', mean_const]

theorem expected_index {X : Matrix n D} {Y : Matrix n E} (k : ℕ)
    (hx : NoTies X) (hy : NoTies Y) : expected k X Y = index k X Y :=
  Prod.ext (fixed_score k hx hy) (fixed_score k hy hx)

/-- P6. Row permutation invariance, identity even under ties, and agreement
with ascending row ID when each anchor sees distinct distances. -/
theorem tie_handling (h : Valid n k) (X : Matrix n D) (Y : Matrix n E) :
    (∀ e, expected k (relabel X e) (relabel Y e) = expected k X Y) ∧
    expected k X X = (1, 1) ∧
    (NoTies X → NoTies Y → expected k X Y = index k X Y) :=
  ⟨expected_relabel k X Y, expected_identity h X, expected_index k⟩

end TNC
