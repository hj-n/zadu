import Stress.Line

noncomputable section
namespace Stress
variable {n : ℕ}

/-- On the two-spike example an isotonic fit has only two relevant values.
Even a pair of different rows at distance zero must use f(0). -/
theorem two_levels (a b : Fin n) (hab : a ≠ b) (f : ℝ → ℝ) :
    isoErr (star a) (star b) f =
      2*((n:ℝ)-1) - 4*(n-1 : ℝ)*f 0 - 4*(f 1 - f 0) +
      (n:ℝ)*(n-1 : ℝ)*(f 0)^2 + 2*(n-1 : ℝ)*((f 1)^2 - (f 0)^2) := by
  have he (i j : Fin n) :
      ((star b).d i j - f ((star a).d i j))^2 =
      (star b).d i j ^ 2 + (-2*f 0) * (star b).d i j +
      (-2*(f 1 - f 0)) * ((star a).d i j * (star b).d i j) +
      (f 0)^2 + ((f 1)^2 - (f 0)^2) * (star a).d i j := by
    rcases binary a i j with h | h <;> rw [h] <;> ring
  simp only [isoErr, he, off_add, off_mul, off_const, off_mass, off_energy, off_dot,
    star_energy, star_dot a b hab, star_mass]
  ring

theorem pooled (hn : 2 ≤ n) (a b : Fin n) (hab : a ≠ b) :
    IsLeast (errors (star a) (star b)) (energy (star b) * (1 - 2 / (n:ℝ))) := by
  have h2 : (2:ℝ) ≤ n := by exact_mod_cast hn
  have hp : (0:ℝ) < n := by linarith
  constructor
  · refine ⟨fun _ => 2/(n:ℝ), monotone_const, ?_⟩
    rw [two_levels a b hab, star_energy]
    field_simp
    ring
  · rintro _ ⟨f,hf,rfl⟩
    have hdiff : 0 ≤ f 1 - f 0 := sub_nonneg.mpr (hf zero_le_one)
    have h₁ : (0:ℝ) ≤ n-1 := by linarith
    have h₂ : (0:ℝ) ≤ n-2 := by linarith
    rw [two_levels a b hab, star_energy, ← sub_nonneg]
    let m := (n : ℝ)
    have eq :
        2*(m-1) - 4*(m-1)*f 0 - 4*(f 1 - f 0) +
        m*(m-1)*(f 0)^2 + 2*(m-1)*((f 1)^2 - (f 0)^2) -
        2*(m-1)*(1 - 2/m) =
        (m-1)*(m-2)*(f 0 - 2/m)^2 + 2*(m-1)*(f 1 - 2/m)^2 +
        4*(m-2)/m * (f 1 - f 0) := by
      unfold m
      field_simp
      ring
    rw [eq]
    unfold m
    positivity

theorem nm_attained (hn : 2 ≤ n) (a b : Fin n) (hab : a ≠ b) :
    nm (star a) (star b) = nmMax n := by
  rw [nm, (pooled hn a b hab).csInf_eq, mul_div_cancel_left₀ _ (star_pos hn b).ne', nmMax]

/-- At fixed n the two maxima occur on the very same pair of real lines.
The lower endpoints are also simultaneous. Ordinary Stress covers [0,∞). -/
theorem sharp (n : ℕ) (hn : 2 ≤ n) :
    (∀ x y : Space n, 0 < energy x → 0 < energy y →
      0 ≤ raw x y ∧ (0 ≤ sn x y ∧ sn x y ≤ snMax n) ∧ (0 ≤ nm x y ∧ nm x y ≤ nmMax n)) ∧
    (snMax n < 1 ∧ nmMax n < 1) ∧
    ∃ a b : Fin n, a ≠ b ∧ 0 < energy (star a) ∧ 0 < energy (star b) ∧
      sn (star a) (star b) = snMax n ∧ nm (star a) (star b) = nmMax n ∧
      (raw (star a) (star a) = 0 ∧ sn (star a) (star a) = 0 ∧ nm (star a) (star a) = 0) ∧
      ∀ t : ℝ, 0 ≤ t → 0 < energy (spike a (1+t)) ∧ raw (star a) (spike a (1+t)) = t := by
  let a : Fin n := ⟨0,by omega⟩
  let b : Fin n := ⟨1,by omega⟩
  have hab : a ≠ b := by simp [a,b]
  exact ⟨fun x y hx hy => ⟨Real.sqrt_nonneg _,sn_bound hn x y hx hy,nm_bound hn x y hy⟩,
    strict hn, a, b, hab, star_pos hn a, star_pos hn b, sn_attained hn a b hab,
    nm_attained hn a b hab, identity _ (star_pos hn a), raw_attained hn a⟩

end Stress
