import SRho.Ranks

noncomputable section
namespace SRho
open Finset

/-! A quadratic number of long pairs have ranks a quadratic distance from
the mean. The estimates are deliberately conservative. -/
def far (g n : ℕ) := box (range n) (Ico (g-n) g)
def short (n : ℕ) := box (range (3*n)) (Ico (3*n) (6*n))
def tailBox (g n : ℕ) := box (range (2*n)) (Ico (g-2*n) g)

variable {g n : ℕ}

theorem far_subset (h : 8*n ≤ g) : far g n ⊆ edges g := by
  rintro ⟨⟨i,j⟩,a,b⟩ he
  simp only [far,box,mem_product,mem_range,mem_Ico] at he
  rw [mem_edges]
  omega

theorem long_rank (h : 8*n ≤ g) {e : Edge} (he : e ∈ far g n) :
    45 * (n : ℝ)^2 ≤ rank g x e := by
  have hedge := far_subset h he
  have hgap : g - 2*n < gap e := by
    rcases e with ⟨⟨i,j⟩,a,b⟩
    simp only [far,box,mem_product,mem_range,mem_Ico] at he
    unfold gap
    simp only
    omega
  unfold gap at hgap
  have hs : short n ⊆ (edges g).filter (fun d => dist x d < dist x e) := by
    rintro ⟨⟨i,j⟩,a,b⟩ hd
    simp only [short,box,mem_product,mem_range,mem_Ico] at hd
    have hm : ((i,j),a,b) ∈ edges g := by rw [mem_edges]; omega
    exact mem_filter.mpr ⟨hm, gap_order local_maps.1 hm hedge (by simp only [gap]; omega)⟩
  have ht : (edges g).filter (fun d => dist x e < dist x d) ⊆ tailBox g n := by
    rintro ⟨⟨i,j⟩,a,b⟩ hd
    obtain ⟨hm,hl⟩ := mem_filter.mp hd
    have hh : gap e ≤ gap ((i,j),a,b) :=
      le_of_not_gt fun h' => hl.not_ge (gap_order local_maps.1 hm hedge h').le
    rw [mem_edges] at hm
    simp only [gap] at hh
    simp only [tailBox,box,mem_product,mem_range,mem_Ico,mem_univ,and_true]
    omega
  have hs' := card_le_card hs
  have ht' := card_le_card ht
  rw [short,box_card,card_range,Nat.card_Ico,show 6*n-3*n=3*n by omega] at hs'
  rw [tailBox,box_card,card_range,Nat.card_Ico,show g-(g-2*n)=2*n by omega] at ht'
  have ha := Nat.cast_le (α := ℝ) |>.mpr hs'
  have hb := Nat.cast_le (α := ℝ) |>.mpr ht'
  push_cast at ha hb
  unfold rank vote
  rw [sum_sub_distrib,sum_boole,sum_boole]
  linarith

theorem energy_lower (h : 8*n ≤ g) :
    18225 * (n : ℝ)^6 ≤ energy g x := by
  have hc : (far g n).card = n*n*9 := by
    rw [far,box_card,card_range,Nat.card_Ico,show g-(g-n)=n by omega]
  have he : ∑ _e ∈ far g n, (45 * (n : ℝ)^2)^2 = 18225 * (n : ℝ)^6 := by
    rw [sum_const,nsmul_eq_mul,hc]
    push_cast
    ring
  rw [← he]
  apply le_trans _ (sum_le_sum_of_subset_of_nonneg (far_subset h) (fun _ _ _ => sq_nonneg _))
  exact sum_le_sum fun _ he' => pow_le_pow_left₀ (by positivity) (long_rank h he') 2

/-- At fixed triple spacing the gap to one is O(1/g²). -/
theorem estimate (h : 8*n ≤ g) (hu : g ≤ 16*n) (hn : 0 < n) :
    0 < energy g x ∧ 0 < energy g y ∧
    1 - 5300 / (n : ℝ)^2 < rho g ∧ rho g < 1 := by
  have hp : (0 : ℝ) < n := by exact_mod_cast hn
  have hl := energy_lower h
  have hx : 0 < energy g x := lt_of_lt_of_le (by positivity) hl
  have hgu : (g : ℝ) ≤ 16 * (n : ℝ) := by exact_mod_cast hu
  have ha : error g ≤ 2916 * (16 * (n : ℝ))^4 :=
    (error_upper g).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) hgu 4) (by norm_num))
  have hb : error g * (n : ℝ)^2 < 5300 * (2 * energy g x) := by
    have hh := mul_le_mul_of_nonneg_right ha (sq_nonneg (n : ℝ))
    linarith [show (0:ℝ) < (n : ℝ)^6 by positivity]
  rw [rho_identity hx,same_energy]
  refine ⟨hx,hx,sub_lt_sub_left ?_ 1, sub_lt_self _ (div_pos (error_pos (by omega)) (by positivity))⟩
  exact (div_lt_div_iff₀ (by positivity) (by positivity)).mpr hb

/-- P1. Every sufficiently large number of triples works. -/
theorem near_one {ε : ℝ} (he : 0 < ε) :
    ∃ G : ℕ, ∀ g ≥ G, 0 < g ∧ nearest g x nx ∧ nearest g y ny ∧
      (∀ i ∈ rows g, nn nx i ≠ nn ny i) ∧
      ((rows g).filter fun i => nn nx i = nn ny i).card = 0 ∧
      0 < energy g x ∧ 0 < energy g y ∧ 1 - ε < rho g ∧ rho g < 1 := by
  obtain ⟨m,hm⟩ := exists_nat_gt (5300 / ε)
  have hm' : 0 < m := by exact_mod_cast (show (0:ℝ) < m from lt_trans (by positivity) hm)
  refine ⟨8*m, fun g hg => ?_⟩
  let n := g / 8
  have hn : m ≤ n := by omega
  have hp : (1:ℝ) ≤ n := by exact_mod_cast (show 1 ≤ n by omega)
  have hmn : (m : ℝ) ≤ n := by exact_mod_cast hn
  have ha : 5300 / ε < (n : ℝ)^2 := hm.trans_le (by nlinarith)
  have hb : 5300 / (n : ℝ)^2 < ε := by
    rw [div_lt_iff₀ (by nlinarith : 0 < (n : ℝ)^2), mul_comm, ← div_lt_iff₀ he]
    exact ha
  obtain ⟨hx,hy,hl,hr⟩ := estimate (n := n) (g := g) (by omega) (by omega) (by omega)
  obtain ⟨a,b,c,d⟩ := changed g
  exact ⟨by omega,a,b,c,d,hx,hy,(sub_lt_sub_left hb 1).trans hl,hr⟩

end SRho
