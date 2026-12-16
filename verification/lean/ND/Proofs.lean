import ND.Copies
import ND.Witness

namespace ND
open LCMC (byIndex)

/-- The upper bound for symmetric distances is attained already on an integer line.
The set includes all aligned pairs of one-dimensional inputs with n rows. -/
theorem one_maximum (mode : Mode) {n : ℕ} (hn : 1 < n) :
    IsGreatest {s : ℝ | ∃ x y : Fin n → ℕ,
      s = score mode 1 (byIndex (line x)) (byIndex (line y))} (Real.sqrt (oneSq n : ℝ)) := by
  constructor
  · exact ⟨fun _ => 0, paired, (one_attained mode hn).symm⟩
  · rintro _ ⟨x, y, rfl⟩
    exact one_upper mode hn (line_symm x) (line_symm y)

end ND
