import TNC.Ties

namespace TNC

/-- A nonnegative distance matrix and its square induce the same comparisons,
including equal distances. The fixture runner can use integer sums of squares. -/
theorem square_order {n : ℕ} {R : Type} [Semiring R] [LinearOrder R]
    [PosMulStrictMono R] [MulPosMono R] (X : Matrix n R) (h : ∀ i j, 0 ≤ X i j) :
    SameOrder X (fun i j => X i j * X i j) :=
  fun i j l _ _ => mul_self_lt_mul_self_iff (h i j) (h i l)

end TNC
