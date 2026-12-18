import DTM.Chazal

/-! A regular tetrahedron and two coincident pairs. -/
namespace DTM.Witness
open Finset

def x (i : Fin 4) : ℤ × ℤ × ℤ :=
  #[(1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1)][i.val]!
def y (i : Fin 4) : ℤ := #[0,0,1,1][i.val]!

def dx (i j : Fin 4) :=
  ((x i).1 - (x j).1)^2 + ((x i).2.1 - (x j).2.1)^2 + ((x i).2.2 - (x j).2.2)^2
def dy (i j : Fin 4) := (y i - y j)^2

/-- Within the two groups of size two, list the anchor and its partner first. -/
def order : Order 4 := fun i =>
  (if i.val % 2 = 1 then Equiv.swap (0 : Fin 4) 1 else Equiv.refl _).trans
    (if i.val < 2 then Equiv.refl _ else
      (Equiv.swap (0 : Fin 4) 2).trans (Equiv.swap (1 : Fin 4) 3))

set_option maxHeartbeats 4000000 in
theorem geometry :
    dx 0 2 = 8 ∧ dy 0 2 = 1 ∧
    (∀ i j, 0 ≤ dx i j ∧ dx i j ≤ 8 ∧ 0 ≤ dy i j ∧ dy i j ≤ 1) ∧
    (∀ i, dx i i = 0 ∧ dy i i = 0) ∧
    (∀ i j, dx i (order i j) = (if j.val < 1 then 0 else 8) ∧
            dy i (order i j) = (if j.val < 2 then 0 else 1)) := by
  decide +kernel

noncomputable section
def X : Dist 4 := fun i j => (dx i j : ℝ) / 8
def Y : Dist 4 := fun i j => (dy i j : ℝ) / 1

theorem normalized : Normalized X ∧ Normalized Y := by
  obtain ⟨_, _, h, hs, _⟩ := geometry
  constructor
  · refine ⟨fun i => by simp [X, (hs i).1], fun i j => ?_⟩
    obtain ⟨a,b,_⟩ := h i j
    unfold X
    constructor
    · exact div_nonneg (by exact_mod_cast a) (by norm_num)
    · rw [div_le_iff₀ (by norm_num : (0 : ℝ) < 8), one_mul]
      exact_mod_cast b
  · refine ⟨fun i => by simp [Y, (hs i).2], fun i j => ?_⟩
    simp only [Y, div_one]
    exact_mod_cast (h i j).2.2

private theorem ordered (i j : Fin 4) :
    X i (order i j) = (if j.val < 1 then 0 else 1) ∧
    Y i (order i j) = (if j.val < 2 then 0 else 1) := by
  obtain ⟨hx,hy⟩ := geometry.2.2.2.2 i j
  unfold X Y
  rw [hx, hy]
  split_ifs <;> norm_num

theorem sorted : Sorted X order ∧ Sorted Y order := by
  constructor
  · intro i j k hj
    change j.val ≤ k.val at hj
    dsimp only
    rw [(ordered i j).1, (ordered i k).1]
    split_ifs <;> first | norm_num; done | omega
  · intro i j k hj
    change j.val ≤ k.val at hj
    dsimp only
    rw [(ordered i j).2, (ordered i k).2]
    split_ifs <;> first | norm_num; done | omega

private theorem uniform {D : Dist 4} (σ : ℝ) (r : Fin 4 → ℝ)
    (h : ∀ i j, D i (order i j) = r j) (i : Fin 4) : mass (raw σ D) i = 1 / 4 := by
  let c := ∑ j, Real.exp (-r j / σ)
  have hc : 0 < c := sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty
  have he (k : Fin 4) : raw σ D k = c := by
    unfold raw
    rw [← Equiv.sum_comp (order k)]
    simp only [h, c]
  simp only [mass, he, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_ofNat]
  rw [div_eq_div_iff (by positivity) (by norm_num)]
  ring

theorem topoae_zero (σ : ℝ) : topoae σ X Y = 0 := by
  have hx := uniform (D := X) σ (fun j => if j.val < 1 then 0 else 1)
    (fun i j => (ordered i j).1)
  have hy := uniform (D := Y) σ (fun j => if j.val < 2 then 0 else 1)
    (fun i j => (ordered i j).2)
  simp [topoae, hx, hy]

private theorem first_two {r : ℕ → ℝ} {a : ℝ} (ha : 1 < a) (hb : a ≤ 2)
    (hr : r 0 = 0) : weighted a r = (a - 1) * r 1 / a := by
  have h := Nat.floor_le (show 0 ≤ a by linarith)
  have hk : ⌊a⌋₊ ≤ 2 := by exact_mod_cast (h.trans hb : (⌊a⌋₊ : ℝ) ≤ 2)
  have hl : 1 ≤ ⌊a⌋₊ := Nat.le_floor (by simpa using ha.le)
  unfold weighted
  dsimp only
  rcases (show ⌊a⌋₊ = 1 ∨ ⌊a⌋₊ = 2 by omega) with he|he
  · simp [he, hr]
  · rw [he] at h
    norm_num at h
    have eq := le_antisymm hb h
    rw [he]
    norm_num [eq, sum_range_succ, hr]

theorem chazal_attains {m : ℝ} (hm : 1 / 4 < m) (hm' : m ≤ 1 / 2) :
    chazal m X Y order order = chazalBound 4 m := by
  have ha : 1 < (↑(4 : ℕ) : ℝ) * m := by norm_num; linarith
  have hb : (↑(4 : ℕ) : ℝ) * m ≤ 2 := by norm_num; linarith
  have hx (i : Fin 4) : point X order m i = chazalBound 4 m := by
    have h : row X order i 1 = 1 := by
      rw [row, dif_pos (by decide : 1 < 4), (ordered i _).1]
      norm_num
    unfold point chazalBound
    rw [first_two ha hb (first_zero normalized.1 sorted.1 i), h, mul_one, sub_div,
      div_self (by linarith)]
  have hy (i : Fin 4) : point Y order m i = 0 := by
    have h : row Y order i 1 = 0 := by
      rw [row, dif_pos (by decide : 1 < 4), (ordered i _).2]
      norm_num
    unfold point
    rw [first_two ha hb (first_zero normalized.2 sorted.2 i), h, mul_zero, zero_div,
      Real.sqrt_zero]
  have hpos : 0 ≤ chazalBound 4 m := Real.sqrt_nonneg _
  simp only [chazal, hx, hy, sub_zero, abs_of_nonneg hpos, sum_const, card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  rw [mul_comm, mul_div_cancel_right₀ _ (by norm_num)]

theorem counterexample {σ : ℝ} (_hs : 0 < σ) :
    topoae σ X Y = 0 ∧ chazal (1/2) X Y order order = Real.sqrt (1/2) := by
  refine ⟨topoae_zero σ, ?_⟩
  rw [chazal_attains (by norm_num) le_rfl]
  norm_num [chazalBound]

end
end DTM.Witness
