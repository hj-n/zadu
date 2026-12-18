"""Stable exact reductions over blocks of unique pairwise distances."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from zadu.engine.resources import PairStatistics, PairStrategy

from .stress import difference


class PairAccumulator:
    """Combine batch moments without retaining individual pair distances."""

    def __init__(
        self,
        *,
        needs_stress: bool = True,
        needs_scale: bool = True,
        needs_pearson: bool = True,
        distance_exponents: tuple[int, int] = (0, 0),
    ) -> None:
        self.distance_exponents = distance_exponents
        self._orig_shift = 0
        self._difference_shift = 0
        self.needs_stress = needs_stress
        self.needs_scale = needs_scale
        self.needs_pearson = needs_pearson
        self.count = 0
        self.mean_orig = 0.0
        self.mean_emb = 0.0
        self.m2_orig = 0.0
        self.m2_emb = 0.0
        self.co_moment = 0.0
        self.sum_orig_squared = 0.0
        self.sum_emb_squared = 0.0
        self.sum_product = 0.0
        self.sum_squared_difference = 0.0
        self._sum_orig_correction = 0.0
        self._sum_emb_correction = 0.0
        self._sum_product_correction = 0.0
        self._sum_difference_correction = 0.0
        self.min_orig = math.inf
        self.max_orig = -math.inf
        self.min_emb = math.inf
        self.max_emb = -math.inf
        self.block_count = 0

    def update(
        self,
        orig_distances: npt.NDArray,
        emb_distances: npt.NDArray,
    ) -> None:
        orig = np.asarray(orig_distances, dtype=np.float64)
        emb = np.asarray(emb_distances, dtype=np.float64)
        if orig.shape != emb.shape:
            raise ValueError("Pair-distance blocks must have matching shapes")
        batch_count = orig.size
        if batch_count == 0:
            return
        if (
            not np.all(np.isfinite(orig))
            or not np.all(np.isfinite(emb))
            or np.any(orig < 0)
            or np.any(emb < 0)
        ):
            raise ValueError("Pair distances must be finite and non-negative")

        if self.needs_scale:
            self._add_sum("orig", float(np.vdot(orig, orig)))
            self._orig_shift = self.distance_exponents[0]
        elif self.needs_stress:
            self._add_squares("orig", orig, self.distance_exponents[0])
        if self.needs_scale:
            self._add_sum("emb", float(np.vdot(emb, emb)))
            self._add_sum("product", float(np.vdot(orig, emb)))
        if self.needs_stress:
            delta, unit = difference(orig, emb, self.distance_exponents)
            self._add_squares("difference", delta, unit)

        new_count = self.count + batch_count
        self.min_orig = min(self.min_orig, float(np.min(orig)))
        self.min_emb = min(self.min_emb, float(np.min(emb)))
        max_orig = max(self.max_orig, float(np.max(orig)))
        max_emb = max(self.max_emb, float(np.max(emb)))
        if self.needs_pearson:
            # Change units before taking products. Each new maximum rescales
            # all earlier moments, including the cross term, in constant space.
            if self.count:
                rx = self.max_orig / max_orig if max_orig else 1.0
                ry = self.max_emb / max_emb if max_emb else 1.0
                self.mean_orig *= rx
                self.mean_emb *= ry
                self.m2_orig *= rx * rx
                self.m2_emb *= ry * ry
                self.co_moment *= rx * ry
            orig = orig / (max_orig or 1.0)
            emb = emb / (max_emb or 1.0)
            batch_mean_orig = float(np.mean(orig, dtype=np.float64))
            batch_mean_emb = float(np.mean(emb, dtype=np.float64))
            centered_orig, centered_emb = orig, emb
            centered_orig -= batch_mean_orig
            centered_emb -= batch_mean_emb
            batch_m2_orig = float(np.vdot(centered_orig, centered_orig))
            batch_m2_emb = float(np.vdot(centered_emb, centered_emb))
            batch_co_moment = float(np.vdot(centered_orig, centered_emb))
            if self.count == 0:
                self.mean_orig = batch_mean_orig
                self.mean_emb = batch_mean_emb
                self.m2_orig = batch_m2_orig
                self.m2_emb = batch_m2_emb
                self.co_moment = batch_co_moment
            else:
                combine_weight = self.count * batch_count / new_count
                delta_orig = batch_mean_orig - self.mean_orig
                delta_emb = batch_mean_emb - self.mean_emb
                self.m2_orig += batch_m2_orig + delta_orig**2 * combine_weight
                self.m2_emb += batch_m2_emb + delta_emb**2 * combine_weight
                self.co_moment += (
                    batch_co_moment + delta_orig * delta_emb * combine_weight
                )
                self.mean_orig += delta_orig * batch_count / new_count
                self.mean_emb += delta_emb * batch_count / new_count

        self.count = new_count
        self.max_orig = max_orig
        self.max_emb = max_emb
        self.block_count += 1

    def _add_squares(self, name, values, unit):
        """Keep squared norms in safe binary units, including tiny residuals."""
        peak = max(abs(float(np.min(values))), abs(float(np.max(values))))
        if not peak:
            return
        exponent = math.frexp(peak)[1]
        if abs(exponent) > 400:
            with np.errstate(under="ignore"):
                values = np.ldexp(values, -exponent)
            unit += exponent
        shift_attr = f"_{name}_shift"
        total_attr = "sum_orig_squared" if name == "orig" else "sum_squared_difference"
        corr_attr = f"_sum_{name}_correction"
        shift = getattr(self, shift_attr)
        total = getattr(self, total_attr)
        if not total or unit > shift:
            factor = 2 * (shift - unit)
            setattr(self, total_attr, math.ldexp(total, factor))
            setattr(self, corr_attr, math.ldexp(getattr(self, corr_attr), factor))
            setattr(self, shift_attr, unit)
            shift = unit
        self._add_sum(
            name, math.ldexp(float(np.vdot(values, values)), 2 * (unit - shift))
        )

    def _add_sum(self, name: str, value: float) -> None:
        total_name = {
            "orig": "sum_orig_squared",
            "emb": "sum_emb_squared",
            "product": "sum_product",
            "difference": "sum_squared_difference",
        }[name]
        correction_name = f"_sum_{name}_correction"
        total = getattr(self, total_name)
        adjusted = value - getattr(self, correction_name)
        updated = total + adjusted
        setattr(self, correction_name, (updated - total) - adjusted)
        setattr(self, total_name, updated)

    def finalize(
        self,
        *,
        strategy: PairStrategy,
        block_rows: int | None,
        chunk_pairs: int | None,
    ) -> PairStatistics:
        if self.count < 1:
            raise RuntimeError("Pair statistics require at least one distance pair")
        return PairStatistics(
            count=self.count,
            mean_orig=self.mean_orig,
            mean_emb=self.mean_emb,
            m2_orig=self.m2_orig,
            m2_emb=self.m2_emb,
            co_moment=self.co_moment,
            sum_orig_squared=self.sum_orig_squared,
            sum_emb_squared=self.sum_emb_squared,
            sum_product=self.sum_product,
            sum_squared_difference=self.sum_squared_difference,
            stress_shift=self._difference_shift - self._orig_shift,
            min_orig=self.min_orig,
            max_orig=self.max_orig,
            min_emb=self.min_emb,
            max_emb=self.max_emb,
            strategy=strategy,
            block_count=self.block_count,
            block_rows=block_rows,
            chunk_pairs=chunk_pairs,
        )


def stress_from_statistics(statistics: PairStatistics) -> float:
    if statistics.max_orig <= 0:
        raise ValueError("Stress is undefined when all pairwise distances are zero")
    a = statistics.sum_orig_squared
    error = statistics.sum_squared_difference
    if not (math.isfinite(a) and math.isfinite(error) and a > 0 and error >= 0):
        raise ValueError("Invalid Stress sums of squares")
    if statistics.max_emb == 0:
        return 1.0
    try:
        return math.ldexp(math.sqrt(error) / math.sqrt(a), statistics.stress_shift)
    except OverflowError as exc:
        raise ValueError("Stress exceeds the finite float64 range") from exc


def scale_normalized_stress_from_statistics(statistics: PairStatistics) -> float:
    if statistics.max_orig <= 0 or statistics.max_emb <= 0:
        raise ValueError(
            "Scale-normalized stress is undefined when all pairwise distances "
            "are zero"
        )
    sum_orig_squared = statistics.sum_orig_squared
    if statistics.scale_residual_squared is not None:
        return math.sqrt(statistics.scale_residual_squared / sum_orig_squared)
    sum_emb_squared = statistics.sum_emb_squared
    sum_product = statistics.sum_product
    alpha = sum_product / sum_emb_squared
    numerator = sum_orig_squared - 2 * alpha * sum_product + alpha**2 * sum_emb_squared
    scale = max(sum_orig_squared, abs(2 * alpha * sum_product), 1.0)
    tolerance = 64 * np.finfo(np.float64).eps * scale
    if numerator < -tolerance:
        raise RuntimeError(
            "Scale-normalized stress accumulated a negative squared residual"
        )
    return math.sqrt(max(0.0, numerator) / sum_orig_squared)


def pearson_from_statistics(statistics: PairStatistics) -> float:
    if statistics.count < 3:
        raise ValueError("Pearson correlation requires at least 3 samples")
    if statistics.refined_pearson is not None:
        value = statistics.refined_pearson
    else:
        if (
            statistics.min_orig == statistics.max_orig
            or statistics.min_emb == statistics.max_emb
            or statistics.m2_orig <= 0
            or statistics.m2_emb <= 0
        ):
            raise ValueError("Pearson correlation is undefined for constant distances")
        if not all(
            map(
                math.isfinite,
                (statistics.m2_orig, statistics.m2_emb, statistics.co_moment),
            )
        ):
            raise ValueError("Pearson moments must be finite")
        norm_orig = math.sqrt(statistics.m2_orig)
        norm_emb = math.sqrt(statistics.m2_emb)
        value = (statistics.co_moment / norm_orig) / norm_emb
    if not math.isfinite(value) or abs(value) > 1 + 1e-12:
        raise ValueError("Invalid Pearson correlation outside [-1, 1]")
    return float(np.clip(value, -1.0, 1.0))
