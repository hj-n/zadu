import IVM.Bounds

noncomputable section
namespace IVM
open Finset

/-- t singleton classes, at least two rows in every remaining class,
with the surplus in the last class. -/
def size (n k t c : ℕ) :=
  if c < t then 1 else 2 + if c = k-1 then n+t-2*k else 0

def layout (n k t : ℕ) (hk : 2 ≤ k) (p : ℕ → ℕ → ℝ) : Data ℝ :=
  ⟨k,hk,size n k t,fun c => by unfold size; split <;> omega,p⟩

def separate {R : Type} [Semiring R] (c _ : ℕ) : R := c
def overlap {R : Type} [Semiring R] (t c i : ℕ) : R := if c < t then c else if i = 0 then 1 else 0

variable {n k t c i : ℕ} {hk : 2 ≤ k}

theorem size_one (h : c < t) : size n k t c = 1 := if_pos h
theorem size_ge (h : t ≤ c) : 1 < size n k t c := by
  rw [size,if_neg h.not_gt]
  omega

theorem initial (ht : t < k) : ((range k).filter (fun c => c < t)) = range t := by
  ext
  simp only [mem_filter,mem_range]
  omega

theorem size_sum (ht : t < k) (hn : 2*k ≤ n+t) (p : ℕ → ℕ → ℝ) :
    (layout n k t hk p).N = n := by
  have hh (c : ℕ) (_ : c ∈ range k) :
      size n k t c + (if c < t then 1 else 0 : ℕ) =
        2 + (if c = k-1 then n+t-2*k else 0) := by
    unfold size
    split_ifs <;> omega
  have h := sum_congr (s₁ := range k) rfl hh
  have he : k-1 ∈ range k := mem_range.mpr (by omega)
  rw [sum_add_distrib,sum_boole,initial ht,card_range,Nat.cast_id,sum_add_distrib,
    sum_const,card_range,smul_eq_mul] at h
  simp only [sum_ite_eq',if_pos he] at h
  change ∑ c ∈ range k, size n k t c = n
  omega

theorem constant_avg {D : Data ℝ} (h : ∀ i, D.x c i = D.x c 0) (z : ℝ) :
    D.avg c z = dist z (D.x c 0) := by
  have he : ∑ i ∈ D.I c, dist z (D.x c i) = ∑ _i ∈ D.I c, dist z (D.x c 0) :=
    sum_congr rfl fun i _ => by rw [h i]
  rw [Data.avg,he,sum_const,nsmul_eq_mul,show (D.I c).card = D.m c from card_range _,
    mul_div_cancel_left₀ _ (D.mp c).ne']

theorem separate_mass (_hc : c ∈ range k) (n t : ℕ) :
    let D := layout n k t hk separate
    D.mass c + (if c < t then (1:ℝ) else 0) = 2 * D.m c := by
  intro D
  by_cases hs : c < t
  · have hm : D.m c = 1 := size_one hs
    rw [D.single_mass hm,hm,if_pos hs]
    norm_num
  have hm : 1 < D.m c := size_ge (le_of_not_gt hs)
  have he (i : ℕ) : D.cost c i = 2 := by
    have ha : D.a c i = 0 := by simp [Data.a,D,layout,separate]
    obtain ⟨j,hj,hb⟩ := D.rival c i
    have hjc := (mem_erase.mp hj).1
    rw [constant_avg (fun _ => rfl)] at hb
    have hp : 0 < D.b c i := by
      rw [hb]
      change 0 < dist (c:ℝ) (j:ℝ)
      exact dist_pos.mpr (by exact_mod_cast hjc.symm)
    rw [Data.cost,Data.s,if_neg hm.ne',ha,sub_zero,max_eq_right hp.le,div_self hp.ne']
    norm_num
  rw [Data.mass,if_neg hs,add_zero]
  simp [he,Data.I,mul_comm]

theorem upper_attained (hk : 2 ≤ k) (hn : k < n) :
    ∃ D : Data ℝ, D.N = n ∧ D.k = k ∧ D.score = upper n k := by
  let t := forced n k
  have ht : t < k := by unfold t forced; omega
  let D := layout n k t hk separate
  have hN : D.N = n := size_sum ht (by unfold t forced; omega) _
  have hh := sum_congr (s₁ := range k) rfl (fun c hc => separate_mass (hk := hk) hc n t)
  rw [sum_add_distrib,sum_boole,initial ht,card_range,← mul_sum, ← Nat.cast_sum] at hh
  change D.total + (t : ℝ) = 2 * (D.N : ℝ) at hh
  rw [hN] at hh
  refine ⟨D,hN,rfl,?_⟩
  rw [D.score_eq,hN,upper]
  change (D.total - n) / (n:ℝ) = ((n:ℝ) - t) / n
  congr 1
  linarith

end IVM
