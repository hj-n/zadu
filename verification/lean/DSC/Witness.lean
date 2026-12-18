import DSC.Binary

/-! All-class and pairwise DSC use the same centers and the same rows per class. -/
namespace DSC
open Finset

structure Sample (d : ℕ) where
  n : ℕ
  classes : ℕ
  label : ℕ → ℕ
  x : Points ℚ d

namespace Sample
variable {d : ℕ} (u : Sample d)

def rows (p : Finset ℕ) := (range u.n).filter fun i => u.label i ∈ p

def mean (a : ℕ) := center ((range u.n).filter fun i => u.label i = a) u.x

def dist (i a : ℕ) := sq (u.x i) (u.mean a)

def wins (strict : Bool) (p : Finset ℕ) :=
  (u.rows p).filter fun i =>
    ∀ b ∈ p, b = u.label i ∨ u.dist i (u.label i) < u.dist i b ∨
      (strict = false ∧ u.dist i (u.label i) = u.dist i b ∧ u.label i < b)

def score (strict : Bool) (p : Finset ℕ) : ℚ :=
  (u.wins strict p).card / ((u.rows p).card : ℚ)

def allScore (strict : Bool) := u.score strict (range u.classes)

end Sample

namespace Witness

def input : Array (Array ℤ) := #[#[2,3],#[-2,-3],#[-2,0],#[6,0],#[0,-2],#[0,6]]
def output : Array (Array ℤ) := #[#[2,-2],#[-2,2],#[5,6],#[-1,-6],#[6,5],#[-6,-1]]
def sample (z : Array (Array ℤ)) : Sample 2 :=
  ⟨6, 3, fun i => i / 2, fun i j => ((z[i]!)[j.val]! : ℤ)⟩
def X := sample input
def Y := sample output

set_option maxHeartbeats 4000000
set_option maxRecDepth 8192

theorem same_centers :
    ∀ a ∈ range 3, ∀ j : Fin 2, X.mean a j = Y.mean a j ∧
      X.mean a j = if a = j.val + 1 then 2 else 0 := by
  decide +kernel

theorem no_ties :
    ∀ i ∈ range 6, ∀ a ∈ range 3, ∀ b ∈ range 3, a ≠ b →
      X.dist i a ≠ X.dist i b ∧ Y.dist i a ≠ Y.dist i b := by
  decide +kernel

theorem pair_scores :
    ∀ p ∈ LTNC.pairs 3, X.score true p = 1/2 ∧ Y.score true p = 1/2 := by
  decide +kernel

theorem all_scores : X.allScore true = 1/2 ∧ Y.allScore true = 0 := by
  decide +kernel

/-- Three of six rows pass before projection and none pass afterward, despite perfect Label T&C. -/
theorem reversal :
    X.allScore true = 1/2 ∧ Y.allScore true = 0 ∧
    LTNC.score 3 (X.score true) (Y.score true) = 1 ∧
    LTNC.score 3 (Y.score true) (X.score true) = 1 := by
  have he : ∀ p ∈ LTNC.pairs 3, X.score true p = Y.score true p :=
    fun p hp => (pair_scores p hp).1.trans (pair_scores p hp).2.symm
  have hl : LTNC.loss 3 (X.score true) (Y.score true) = 0 :=
    sum_eq_zero fun p hp => by simp [he p hp]
  have hr : LTNC.loss 3 (Y.score true) (X.score true) = 0 :=
    sum_eq_zero fun p hp => by simp [he p hp]
  exact ⟨all_scores.1,all_scores.2,by simp [LTNC.score,hl],by simp [LTNC.score,hr]⟩

end Witness
end DSC
