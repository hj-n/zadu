import MRRE.Score

/-! A rank-level certificate for the 30-observation regression case. The
Python test separately checks that integer Euclidean coordinates realize
the required ranks at every anchor, with no ties. -/
namespace MRRE

set_option maxHeartbeats 8000000 in
set_option maxRecDepth 8192 in
theorem paper_ratio :
    (if paper 30 20 = 0 then (1 : ℚ) else 1 - cost 30 20 12 / paper 30 20)
      = -193310915 / 17273270389 := by
  decide +kernel

/-- All 30 anchors have the same negative preservation score under this
relation between projected and original ranks, regardless of row labeling. -/
theorem paper_counterexample (a : Rows 30) :
    score .paper 20 a (fun i => candidate 12 (a i)) = -193310915 / 17273270389 ∧
    score .paper 20 a (fun i => candidate 12 (a i)) < 0 := by
  have he : score .paper 20 a (fun i => candidate 12 (a i)) =
      -193310915 / 17273270389 := by
    simp only [score, quality, divisor, candidate_cost, paper_ratio, TNC.mean_const]
  exact ⟨he, he.trans_lt (by decide +kernel)⟩

set_option maxHeartbeats 10000000 in
set_option maxRecDepth 8192 in
theorem maximal_cut : theoretical 30 20 = cost 30 20 12 := by decide +kernel

theorem theoretical_witness (a : Rows 30) :
    score .theoretical 20 a (fun i => candidate 12 (a i)) = 0 := by
  have hp := theoretical_pos (k := 20) (n := 30) (by decide) (by decide)
  simp only [score, quality, divisor, candidate_cost, ← maximal_cut,
    if_neg hp.ne', div_self hp.ne', sub_self, TNC.mean_const]

end MRRE
