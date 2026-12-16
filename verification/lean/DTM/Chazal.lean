import DTM.TopoAE
import Mathlib.Data.Real.Sqrt

namespace DTM
open Finset
variable {n : ℕ}

/-- a = n * mass. Take floor(a) full atoms and the fractional part of the next.
The same formula runs on rational squared distances in the fixture checker. -/
def weighted {R : Type} [Field R] [LinearOrder R] [FloorSemiring R]
    (a : R) (r : ℕ → R) : R :=
  let k := ⌊a⌋₊
  ((∑ j ∈ range k, r j) + (a - k) * r k) / a

noncomputable section

abbrev Order (n : ℕ) := Fin n → Equiv.Perm (Fin n)

def Sorted (D : Dist n) (e : Order n) : Prop :=
  ∀ i, Monotone fun j => D i (e i j)

def row (D : Dist n) (e : Order n) (i : Fin n) (j : ℕ) :=
  if h : j < n then D i (e i ⟨j, h⟩) else 0

def point (D : Dist n) (e : Order n) (m : ℝ) (i : Fin n) :=
  Real.sqrt (weighted (n * m) (row D e i))

def chazal (m : ℝ) (X Y : Dist n) (e f : Order n) :=
  (∑ i, |point X e m i - point Y f m i|) / (n : ℝ)

def chazalBound (n : ℕ) (m : ℝ) := Real.sqrt (1 - 1 / (n * m))

variable {D X Y : Dist n} {e f : Order n} {m : ℝ}

theorem first_zero (hd : Normalized D) (he : Sorted D e) (i : Fin n) :
    row D e i 0 = 0 := by
  have hn := (Nat.zero_le i.val).trans_lt i.isLt
  rw [row, dif_pos hn]
  have h := he i (show (⟨0, hn⟩ : Fin n) ≤ (e i).symm i from Nat.zero_le _)
  dsimp only at h
  rw [Equiv.apply_symm_apply, hd.self] at h
  exact le_antisymm h (hd.bounds _ _).1

/-- The first whole atom contributes zero, even if several distances vanish. -/
theorem weighted_bounds {a : ℝ} (ha : 1 < a) {r : ℕ → ℝ}
    (h0 : r 0 = 0) (hr : ∀ j, 0 ≤ r j ∧ r j ≤ 1) :
    0 ≤ weighted a r ∧ weighted a r ≤ 1 - 1 / a := by
  have ha' : 0 < a := by linarith
  have hk := Nat.floor_le ha'.le
  have h1 : 1 ≤ ⌊a⌋₊ := Nat.le_floor (by simpa using ha.le)
  have hc : ∑ j ∈ range ⌊a⌋₊, r j ≤ (⌊a⌋₊ : ℝ) - 1 := by
    obtain ⟨k, h⟩ := Nat.exists_eq_add_of_le h1
    rw [h, add_comm 1 k, sum_range_succ', h0, add_zero]
    have hb := sum_le_sum (s := range k) (fun j _ => (hr (j + 1)).2)
    simpa using hb
  have hf := mul_le_mul_of_nonneg_left (hr ⌊a⌋₊).2 (sub_nonneg.mpr hk)
  unfold weighted
  dsimp only
  constructor
  · exact div_nonneg (add_nonneg (sum_nonneg fun j _ => (hr j).1)
      (mul_nonneg (sub_nonneg.mpr hk) (hr _).1)) ha'.le
  · rw [div_le_iff₀ ha', sub_mul 1 (1 / a), one_mul, div_mul_cancel₀ _ ha'.ne']
    linarith

theorem point_bounds (hd : Normalized D) (he : Sorted D e) (ha : 1 < n * m)
    (i : Fin n) : 0 ≤ point D e m i ∧ point D e m i ≤ chazalBound n m := by
  have hr (j : ℕ) : 0 ≤ row D e i j ∧ row D e i j ≤ 1 := by
    unfold row
    split
    · exact hd.bounds _ _
    · norm_num
  exact ⟨Real.sqrt_nonneg _, Real.sqrt_le_sqrt (weighted_bounds ha (first_zero hd he i) hr).2⟩

/-- P2. The public domain has 1 < n*m < n. The bound also holds at n*m = n. -/
theorem chazal_bounds (hx : Normalized X) (hy : Normalized Y)
    (he : Sorted X e) (hf : Sorted Y f) (ha : 1 < n * m) (hm : m ≤ 1) :
    0 ≤ chazal m X Y e f ∧ chazal m X Y e f ≤ chazalBound n m := by
  have hn : (0 : ℝ) < n := by nlinarith [Nat.cast_nonneg (α := ℝ) n]
  constructor
  · exact div_nonneg (sum_nonneg fun _ _ => abs_nonneg _) hn.le
  · rw [chazal, div_le_iff₀ hn]
    have hi (i : Fin n) : |point X e m i - point Y f m i| ≤ chazalBound n m := by
      obtain ⟨ax, bx⟩ := point_bounds hx he ha i
      obtain ⟨ay, by'⟩ := point_bounds hy hf ha i
      exact abs_sub_le_iff.mpr ⟨by linarith, by linarith⟩
    simpa [mul_comm] using sum_le_sum (s := univ) (fun i _ => hi i)

end
end DTM
