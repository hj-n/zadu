"""Exact NumPy/SciPy resource provider."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import cdist
from scipy.spatial.distance import pdist as scipy_pdist
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression

from zadu.engine.resources import (
    NeighborRanking,
    NeighborStatistics,
    OrderedPairStatistics,
    PairOrder,
    PairStrategy,
    RankComparisons,
    ResourceKey,
    ResourceKind,
    Space,
    TopographicProductStatistics,
    compact_index_dtype,
)
from zadu.kernels import PairAccumulator, dtm, kl, nd, pearson, spearman, stress
from zadu.kernels.lcmc import overlap_scores
from zadu.kernels.ranking import RANK_CELL_BYTES, RankStats, neighbors, rank_rows
from zadu.kernels.tnc import EXPECTED_CELL_BYTES, expected_penalties
from zadu.measures.utils import knn
from zadu.measures.utils import pairwise_dist as pdist
from zadu.measures.utils.validation import validate_positive_real
from zadu.measures.utils.vectorized import rowwise_membership

from .base import BuiltResource

if TYPE_CHECKING:
    from zadu.engine.planner import (
        NeighborStatisticsExecutionPlan,
        PairExecutionPlan,
        RankComparisonExecutionPlan,
        TopographicExecutionPlan,
    )


class NumpyResourceProvider:
    name = "numpy"
    device = "cpu"
    dtype = "float64"
    exact = True
    supports_embedding_batching = False

    def fork(self) -> NumpyResourceProvider:
        """Return a stateless provider context for one embedding worker."""

        return type(self)()

    def invalidate(self, space: Space) -> None:
        """The stateless NumPy provider has no private resources to release."""

        del space

    def can_batch(self, key: ResourceKey) -> bool:
        del key
        return False

    def build_batch(
        self,
        key: ResourceKey,
        points_batch: list[npt.NDArray],
        *,
        distance_matrices: list[npt.NDArray | None],
        condensed_pairs: list[npt.NDArray | None],
        working_memory_bytes: int | None,
        geodesic: bool,
    ) -> list[BuiltResource]:
        """Default batch adapter used by providers for unsupported resources."""

        return [
            self.build(
                key,
                points,
                distance_matrix=distance_matrix,
                condensed_pairs=condensed,
                working_memory_bytes=working_memory_bytes,
                geodesic=geodesic,
            )
            for points, distance_matrix, condensed in zip(
                points_batch,
                distance_matrices,
                condensed_pairs,
                strict=True,
            )
        ]

    def build(
        self,
        key: ResourceKey,
        points: npt.NDArray,
        *,
        distance_matrix: npt.NDArray | None,
        condensed_pairs: npt.NDArray | None,
        working_memory_bytes: int | None,
        geodesic: bool,
    ) -> BuiltResource:
        if key.kind is ResourceKind.DISTANCE_MATRIX:
            value = (
                self.pairwise_geodesic_distance_matrix(points)
                if geodesic
                else pdist.pairwise_distance_matrix(points)
            )
            return BuiltResource(value, "numpy")
        if key.kind is ResourceKind.CONDITIONAL:
            matrix = distance_matrix
            if geodesic and matrix is None:
                matrix = self.pairwise_geodesic_distance_matrix(points)
            value = kl.conditional(points, key.parameter, matrix)
            return BuiltResource(
                value,
                "numpy",
                dict(perplexity=key.parameter, algorithm="gaussian_entropy_fit"),
            )
        if key.kind is ResourceKind.KL_OUTPUT:
            return BuiltResource(kl.geometry(points, distance_matrix), "numpy")
        if key.kind in {ResourceKind.DENSITY, ResourceKind.CHAZAL}:
            build = (
                self.build_densities
                if key.kind is ResourceKind.DENSITY
                else self.build_chazal
            )
            return build(
                (key,),
                points,
                distance_matrix=distance_matrix,
                working_memory_bytes=working_memory_bytes,
                geodesic=geodesic,
            )[0]
        if key.kind is ResourceKind.CONDENSED_PAIRS:
            value = self.condensed_distances(points, geodesic=geodesic)
            return BuiltResource(value, "scipy")
        if key.kind is ResourceKind.PAIR_ORDER:
            distances = (
                self.condensed_distances(points, geodesic=geodesic)
                if distance_matrix is None and condensed_pairs is None
                else self._pair_distances(distance_matrix, condensed_pairs)
            )
            if not np.isfinite(distances).all():
                raise ValueError("Ordered pair distances must be finite")
            index_dtype = compact_index_dtype(distances.size)
            indices = np.argsort(distances).astype(index_dtype, copy=False)
            value = PairOrder(
                indices=indices,
                sorted_ranks=rankdata(distances)[indices],
                min_distance=float(np.min(distances)),
                max_distance=float(np.max(distances)),
            )
            return BuiltResource(
                value,
                "numpy",
                {
                    "pair_count": distances.size,
                    "ordering": "numpy.argsort",
                    "ranks": "scipy.stats.rankdata",
                },
            )
        if key.kind is ResourceKind.NEIGHBOR_RANKING:
            assert key.k is not None
            indices, ranking = knn.knn_with_ranking(
                points, key.k, distance_matrix=distance_matrix
            )
            index_dtype = compact_index_dtype(points.shape[0])
            value = NeighborRanking(
                indices.astype(index_dtype, copy=False),
                ranking.astype(index_dtype, copy=False),
            )
            return BuiltResource(
                value,
                "numpy",
                {"index_dtype": index_dtype.name},
            )
        if key.kind in {ResourceKind.KNN, ResourceKind.STABLE_KNN}:
            assert key.k is not None
            if working_memory_bytes is None:
                raise RuntimeError("Exact kNN requires a working-memory plan")
            stats = RankStats()
            value, block_count, block_rows = self.stable_knn(
                points,
                key.k,
                stats=stats,
                working_memory_bytes=working_memory_bytes,
                geodesic=geodesic,
                distance_matrix=distance_matrix,
            )
            return BuiltResource(
                value,
                "numpy",
                {
                    "algorithm": (
                        "geodesic_index" if geodesic else "filtered_squared_euclidean"
                    ),
                    "order": "index",
                    **vars(stats),
                    "block_count": block_count,
                    "block_rows": block_rows,
                    "working_bytes": working_memory_bytes,
                    "dtype": "float64",
                    "stable_ties": True,
                },
            )
        raise RuntimeError(f"Unsupported NumPy resource kind: {key.kind.value}")

    def build_chazal(
        self, keys, points, *, distance_matrix, working_memory_bytes, geodesic
    ):
        masses = [key.parameter for key in keys]
        values = dtm.profiles(
            points,
            masses,
            matrix=distance_matrix,
            working_bytes=working_memory_bytes,
            geodesic_block=self.geodesic_distance_block if geodesic else None,
        )
        return [
            BuiltResource(
                values[m],
                "numpy",
                dict(
                    algorithm="chazal_sorted_blocks",
                    mass=m,
                    fused_masses=masses,
                    source="points" if distance_matrix is None else "distance_matrix",
                    block_rows=min(
                        len(points), working_memory_bytes // (16 * len(points))
                    ),
                    working_bytes=working_memory_bytes,
                ),
            )
            for m in masses
        ]

    def build_densities(
        self,
        keys: tuple[ResourceKey, ...],
        points: npt.NDArray,
        *,
        distance_matrix: npt.NDArray | None,
        working_memory_bytes: int | None,
        geodesic: bool,
    ) -> list[BuiltResource]:
        """Build every requested Gaussian density in one exact distance pass pair."""

        parameters = tuple(key.parameter for key in keys)
        if not keys or any(
            key.kind is not ResourceKind.DENSITY or parameter is None
            for key, parameter in zip(keys, parameters, strict=True)
        ):
            raise RuntimeError("Density resources require positive sigma parameters")
        sigmas = tuple(
            validate_positive_real(parameter, "sigma") for parameter in parameters
        )
        if distance_matrix is not None:
            return [
                BuiltResource(
                    pdist.distance_matrix_to_density(distance_matrix, sigma),
                    "numpy",
                    {
                        "algorithm": "dense_distance_matrix_density",
                        "sigma": sigma,
                        "source": "distance_matrix",
                        "fused_sigmas": list(sigmas),
                    },
                )
                for sigma in sigmas
            ]
        if working_memory_bytes is None:
            raise RuntimeError("Blockwise density requires a working-memory plan")

        values, details = self.blockwise_densities(
            points,
            sigmas,
            working_memory_bytes=working_memory_bytes,
            geodesic=geodesic,
        )
        return [
            BuiltResource(
                values[sigma],
                "scipy",
                {**details, "sigma": sigma},
            )
            for sigma in sigmas
        ]

    @classmethod
    def blockwise_densities(
        cls,
        points: npt.NDArray,
        sigmas: tuple[float, ...],
        *,
        working_memory_bytes: int,
        geodesic: bool,
    ) -> tuple[dict[float, npt.NDArray], dict[str, object]]:
        """Return normalized exact densities without retaining a dense matrix."""

        n_samples = points.shape[0]
        bytes_per_row = n_samples * 2 * np.dtype(np.float64).itemsize
        if working_memory_bytes < bytes_per_row:
            raise MemoryError("Blockwise density requires at least one distance row")
        block_rows = max(
            1,
            min(n_samples, working_memory_bytes // bytes_per_row),
        )

        exponent = 0
        if not geodesic:
            points, exponent, distance = dtm.euclidean(points, cdist)
        maximum = 0.0
        block_count = 0
        for start in range(0, n_samples, block_rows):
            stop = min(start + block_rows, n_samples)
            distances = (
                cls.geodesic_distance_block(points[start:stop], points)
                if geodesic
                else distance(points[start:stop], points)
            )
            if geodesic:
                np.fill_diagonal(distances[:, start:], 0)
            peak = float(np.max(distances))
            if not np.isfinite(peak):
                raise ValueError("Density-based measures require finite distances")
            maximum = max(maximum, peak)
            block_count += 1
            del distances
        if maximum <= 0:
            raise ValueError(
                "Density-based measures are undefined when all pairwise "
                "distances are zero"
            )

        values = {sigma: np.empty(n_samples, dtype=np.float64) for sigma in sigmas}
        for start in range(0, n_samples, block_rows):
            stop = min(start + block_rows, n_samples)
            relative = (
                cls.geodesic_distance_block(points[start:stop], points)
                if geodesic
                else distance(points[start:stop], points)
            )
            if geodesic:
                np.fill_diagonal(relative[:, start:], 0)
            relative /= maximum
            for sigma in sigmas:
                kernel = np.empty_like(relative)
                pdist.gaussian_kernel(relative, sigma, kernel)
                values[sigma][start:stop] = np.sum(kernel, axis=1)
            del kernel, relative

        for density in values.values():
            density /= np.sum(density)
        return values, {
            "algorithm": "blockwise_two_pass_gaussian_density",
            "source": "points",
            "distance_passes": 2,
            "block_rows": block_rows,
            "block_count": block_count,
            "working_bytes": block_rows * bytes_per_row,
            "maximum_distance": maximum,
            "distance_exponent": exponent,
            "fused_sigmas": list(sigmas),
        }

    def build_pair_statistics(
        self,
        plan: PairExecutionPlan,
        orig: npt.NDArray,
        emb: npt.NDArray,
        *,
        orig_distance_matrix: npt.NDArray | None,
        emb_distance_matrix: npt.NDArray | None,
        orig_condensed: npt.NDArray | None,
        emb_condensed: npt.NDArray | None,
        geodesic: bool,
        distance_exponents: tuple[int, int] = (0, 0),
    ) -> BuiltResource:
        stream_orig, stream_emb = orig, emb
        if plan.strategy in {PairStrategy.STREAMING, PairStrategy.EXTERNAL}:
            if "stress" in plan.metric_ids:
                dx = 0 if geodesic else stress.point_exponent(orig)
                dy = stress.point_exponent(emb)
                distance_exponents = dx, dy
                stream_orig = stress.scale_points(orig, dx)
                stream_emb = stress.scale_points(emb, dy)
            elif set(plan.metric_ids) == {"pearson_r"}:
                if not geodesic:
                    stream_orig = pearson.scaled_points(orig)
                stream_emb = pearson.scaled_points(emb)
        accumulator = PairAccumulator(
            distance_exponents=distance_exponents,
            needs_stress="stress" in plan.metric_ids,
            needs_scale="scale_normalized_stress" in plan.metric_ids,
            needs_pearson="pearson_r" in plan.metric_ids,
        )

        def pair_blocks():
            if plan.strategy is PairStrategy.DENSE:
                if orig_distance_matrix is None or emb_distance_matrix is None:
                    raise RuntimeError(
                        "Dense pair statistics require two distance matrices"
                    )
                assert plan.block_rows is not None
                blocks = self._matrix_pair_blocks(
                    orig_distance_matrix,
                    emb_distance_matrix,
                    plan.block_rows,
                )
            elif plan.strategy is PairStrategy.CONDENSED:
                if orig_condensed is None or emb_condensed is None:
                    raise RuntimeError(
                        "Condensed pair statistics require two condensed arrays"
                    )
                assert plan.chunk_pairs is not None
                blocks = self._condensed_pair_blocks(
                    orig_condensed,
                    emb_condensed,
                    plan.chunk_pairs,
                )
            else:
                assert plan.block_rows is not None
                blocks = self._stream_pair_blocks(
                    stream_orig,
                    stream_emb,
                    plan.block_rows,
                    geodesic=geodesic,
                    check_short=accumulator.needs_stress,
                )

            return blocks

        for orig_distances, emb_distances in pair_blocks():
            accumulator.update(orig_distances, emb_distances)
        statistics = accumulator.finalize(
            strategy=plan.strategy,
            block_rows=plan.block_rows,
            chunk_pairs=plan.chunk_pairs,
        )
        if accumulator.needs_pearson:
            statistics = pearson.refine(
                statistics,
                orig,
                emb,
                geodesic_block=self.geodesic_distance_block if geodesic else None,
            )
        refined_scale = False
        if accumulator.needs_scale and statistics.sum_emb_squared > 0:
            alpha = statistics.sum_product / statistics.sum_emb_squared
            residual = (
                statistics.sum_orig_squared
                - 2 * alpha * statistics.sum_product
                + alpha**2 * statistics.sum_emb_squared
            )
            # Near a perfect fit, sufficient-statistic subtraction loses the
            # residual. Revisit the same bounded pair source instead.
            threshold = np.sqrt(np.finfo(float).eps) * statistics.sum_orig_squared
            if residual <= threshold:

                def squared_residuals():
                    for original, embedded in pair_blocks():
                        delta = np.multiply(embedded, alpha, dtype=np.float64)
                        np.subtract(original, delta, out=delta)
                        yield float(np.vdot(delta, delta))

                statistics = replace(
                    statistics,
                    scale_residual_squared=math.fsum(squared_residuals()),
                )
                refined_scale = True
        if statistics.count != plan.pair_count:
            raise RuntimeError(
                "Pair provider produced an unexpected number of distances "
                f"({statistics.count} != {plan.pair_count})"
            )
        return BuiltResource(
            statistics,
            "numpy",
            {
                "strategy": plan.strategy.value,
                "pair_count": statistics.count,
                "block_count": statistics.block_count,
                "block_rows": plan.block_rows,
                "chunk_pairs": plan.chunk_pairs,
                "working_bytes": plan.working_bytes,
                "fused_metrics": list(plan.metric_ids),
                "distance_exponents": list(distance_exponents),
                "pearson_refined": statistics.refined_pearson is not None,
                "reduction_passes": 1
                + int(refined_scale)
                + int(statistics.refined_pearson is not None),
            },
        )

    def build_ordered_pair_statistics(
        self,
        plan: PairExecutionPlan,
        pair_order: PairOrder | None,
        *,
        orig: npt.NDArray,
        emb: npt.NDArray,
        emb_distance_matrix: npt.NDArray | None,
        emb_condensed: npt.NDArray | None,
        geodesic: bool,
    ) -> BuiltResource:
        if plan.strategy is PairStrategy.EXTERNAL:
            from zadu.kernels.external_order import (
                build_external_ordered_pair_statistics,
            )

            if set(plan.ordered_metric_ids) == {"spearman_rho"}:
                if not geodesic:
                    orig = pearson.scaled_points(orig)
                emb = pearson.scaled_points(emb)
            statistics, details = build_external_ordered_pair_statistics(
                plan,
                orig,
                emb,
                geodesic=geodesic,
            )
            return BuiltResource(statistics, "numpy", details)
        if pair_order is None:
            raise RuntimeError("Ordered pair statistics require a pair order")
        emb_distances = self._pair_distances(
            emb_distance_matrix,
            emb_condensed,
        )
        if (
            emb_distances.size != plan.pair_count
            or pair_order.indices.size != plan.pair_count
            or pair_order.sorted_ranks.size != plan.pair_count
        ):
            raise RuntimeError(
                "Ordered pair provider produced an unexpected number of distances"
            )

        spearman_rho = None
        if "spearman_rho" in plan.ordered_metric_ids:
            if pair_order.min_distance == pair_order.max_distance:
                raise ValueError(
                    "Spearman correlation is undefined for constant distances"
                )
            spearman.validate_distances(emb_distances)
            embedded_ranks = rankdata(emb_distances)
            spearman_rho = spearman.correlation(
                pair_order.sorted_ranks, embedded_ranks[pair_order.indices]
            )

        non_metric_stress = None
        if "non_metric_stress" in plan.ordered_metric_ids:
            if pair_order.max_distance <= 0 or float(np.max(emb_distances)) <= 0:
                raise ValueError(
                    "Non-metric stress is undefined when all pairwise distances "
                    "are zero"
                )
            emb_sorted = emb_distances[pair_order.indices]
            isotonic = IsotonicRegression().fit(
                pair_order.sorted_ranks,
                emb_sorted,
            )
            d_hat = isotonic.predict(pair_order.sorted_ranks)
            residual = emb_sorted - d_hat
            raw_stress = float(np.vdot(residual, residual))
            normalization_factor = float(np.vdot(emb_sorted, emb_sorted))
            non_metric_stress = math.sqrt(raw_stress / normalization_factor)

        statistics = OrderedPairStatistics(
            spearman_rho=spearman_rho,
            non_metric_stress=non_metric_stress,
            strategy=plan.strategy,
            pair_count=plan.pair_count,
        )
        return BuiltResource(
            statistics,
            "numpy",
            {
                "strategy": plan.strategy.value,
                "pair_count": plan.pair_count,
                "working_bytes": plan.working_bytes,
                "fused_metrics": list(plan.ordered_metric_ids),
                "ordering_reused": True,
            },
        )

    def build_topographic_product_statistics(
        self,
        plan: TopographicExecutionPlan,
        orig: npt.NDArray,
        emb: npt.NDArray,
        *,
        orig_knn: npt.NDArray,
        emb_knn: npt.NDArray,
    ) -> BuiltResource:
        orig_indices = np.asarray(orig_knn)[:, : plan.k]
        emb_indices = np.asarray(emb_knn)[:, : plan.k]
        expected_shape = (orig.shape[0], plan.k)
        if orig_indices.shape != expected_shape or emb_indices.shape != expected_shape:
            raise RuntimeError(
                "Topographic Product requires matching planned neighbor tables"
            )

        maximum_dimension = max(orig.shape[1], emb.shape[1])
        bytes_per_row = 16 * plan.k * (maximum_dimension + 5)
        if plan.work_budget_bytes < bytes_per_row:
            raise MemoryError(
                "Topographic Product selected distances exceed the planned "
                "working-memory budget"
            )
        block_rows = min(
            plan.block_rows,
            max(1, plan.work_budget_bytes // bytes_per_row),
        )
        totals = np.full(plan.k, np.nan, dtype=np.float64)
        for requested_k in plan.requested_ks:
            totals[requested_k - 1] = 0.0
        prefix_lengths = np.arange(1, plan.k + 1, dtype=np.float64)
        block_count = 0
        for start in range(0, orig.shape[0], block_rows):
            stop = min(start + block_rows, orig.shape[0])
            orig_neighbors = orig_indices[start:stop]
            emb_neighbors = emb_indices[start:stop]

            orig_to_emb = self.selected_distances(
                orig,
                emb_neighbors,
                start,
                stop,
                geodesic=plan.geodesic,
            )
            orig_to_orig = self.selected_distances(
                orig,
                orig_neighbors,
                start,
                stop,
                geodesic=plan.geodesic,
            )
            if np.any(orig_to_orig <= 0):
                raise ValueError(
                    "Topographic Product is undefined for zero-distance "
                    "original-space neighbors"
                )
            orig_to_emb /= orig_to_orig

            emb_to_emb = self.selected_distances(
                emb,
                emb_neighbors,
                start,
                stop,
                geodesic=False,
            )
            emb_to_orig = self.selected_distances(
                emb,
                orig_neighbors,
                start,
                stop,
                geodesic=False,
            )
            if np.any(emb_to_orig <= 0):
                raise ValueError(
                    "Topographic Product is undefined for zero-distance "
                    "embedded-space neighbors"
                )
            emb_to_emb /= emb_to_orig
            orig_to_emb *= emb_to_emb
            if np.any(orig_to_emb <= 0) or not np.all(np.isfinite(orig_to_emb)):
                raise ValueError(
                    "Topographic Product is undefined for coincident points"
                )

            np.log(orig_to_emb, out=orig_to_emb)
            np.cumsum(orig_to_emb, axis=1, out=orig_to_emb)
            orig_to_emb /= 2 * prefix_lengths
            for requested_k in plan.requested_ks:
                totals[requested_k - 1] += float(np.sum(orig_to_emb[:, :requested_k]))
            block_count += 1

        for requested_k in plan.requested_ks:
            totals[requested_k - 1] /= orig.shape[0] * requested_k
        statistics = TopographicProductStatistics(
            scores=totals,
            block_count=block_count,
            block_rows=block_rows,
        )
        return BuiltResource(
            statistics,
            "numpy",
            {
                "algorithm": "blockwise_selected_distances",
                "k": plan.k,
                "requested_ks": list(plan.requested_ks),
                "block_count": block_count,
                "block_rows": block_rows,
                "working_bytes": block_rows * bytes_per_row,
                "fused_metrics": list(plan.metric_ids),
            },
        )

    def build_expected_tnc(
        self,
        orig: npt.NDArray,
        emb: npt.NDArray,
        ks: tuple[int, ...],
        *,
        ca_ks: tuple[int, ...] = (),
        labels: npt.NDArray | None = None,
        work_bytes: int,
        geodesic: bool,
    ) -> BuiltResource:
        rows = work_bytes // (EXPECTED_CELL_BYTES * len(orig))
        details = {
            "requested_ks": sorted(set(ks + ca_ks)),
            "ordinary_ks": list(ks),
            "class_aware_ks": list(ca_ks),
            "algorithm": "shared_priority_expectation",
            "block_rows": rows,
            "block_count": math.ceil(len(orig) / rows),
            "working_bytes": work_bytes,
        }
        if self.name != "numpy":
            details.update(
                requested_provider=self.name,
                provider_fallback=True,
                fallback_reason="shared_priority_requires_numpy",
            )
        penalties = expected_penalties(
            orig,
            emb,
            ks,
            ca_ks=ca_ks,
            labels=labels,
            work_bytes=work_bytes,
            distance_block=self.geodesic_distance_block if geodesic else None,
        )
        return BuiltResource(penalties, "numpy", details)

    def build_rank_comparisons(
        self,
        plan: RankComparisonExecutionPlan,
        orig: npt.NDArray,
        emb: npt.NDArray,
        *,
        orig_knn: npt.NDArray,
        orig_distance_matrix: npt.NDArray | None,
        emb_distance_matrix: npt.NDArray | None,
    ) -> BuiltResource:
        """Build exact cross-space ranks without retaining full inverse rankings."""

        n_samples = orig.shape[0]
        bytes_per_sort_row = n_samples * RANK_CELL_BYTES
        largest_membership_k = max(plan.membership_ks, default=0)
        bytes_per_row = max(1, bytes_per_sort_row, largest_membership_k**2)
        if plan.work_budget_bytes < bytes_per_row:
            raise MemoryError(
                "Selected-rank sorting requires enough working memory for one row"
            )

        index_dtype = compact_index_dtype(n_samples)
        orig_indices = np.asarray(orig_knn)[:, : plan.k]
        emb_indices = np.empty((n_samples, plan.k), dtype=index_dtype)
        orig_ranks_of_emb = np.empty((n_samples, plan.k), dtype=index_dtype)
        emb_ranks_of_orig = np.empty((n_samples, plan.k), dtype=index_dtype)
        # Always rank Euclidean coordinates from their input values. A rounded
        # matrix built for a different metric must not alter this ordering.
        x_stats, y_stats = RankStats(), RankStats()
        for i, row in enumerate(
            rank_rows(emb, n_samples - 1, plan.block_rows, y_stats)
        ):
            emb_indices[i] = row.indices[: plan.k]
            emb_ranks_of_orig[i] = row.inverse(n_samples)[orig_indices[i]]

        block_count = math.ceil(n_samples / plan.block_rows)
        if plan.geodesic:
            for start in range(0, n_samples, plan.block_rows):
                stop = min(start + plan.block_rows, n_samples)
                distances = self._rank_distance_block(
                    orig, orig_distance_matrix, start, stop, geodesic=True
                )
                for i, values in enumerate(distances, start):
                    values[i] = -np.inf
                    inverse = np.argsort(np.argsort(values, kind="stable"))
                    orig_ranks_of_emb[i] = inverse[emb_indices[i]]
        else:
            for i, row in enumerate(
                rank_rows(orig, n_samples - 1, plan.block_rows, x_stats)
            ):
                orig_ranks_of_emb[i] = row.inverse(n_samples)[emb_indices[i]]

        emb_in_orig = {}
        orig_in_emb = {}
        for k in plan.membership_ks:
            emb_in_orig[k] = rowwise_membership(
                emb_indices[:, :k],
                orig_indices[:, :k],
                max_block_bytes=plan.work_budget_bytes,
            )
            orig_in_emb[k] = rowwise_membership(
                orig_indices[:, :k],
                emb_indices[:, :k],
                max_block_bytes=plan.work_budget_bytes,
            )
        value = RankComparisons(
            orig_ranks_of_emb=orig_ranks_of_emb,
            emb_ranks_of_orig=emb_ranks_of_orig,
            orig_indices=orig_indices,
            emb_indices=emb_indices,
            emb_in_orig=emb_in_orig,
            orig_in_emb=orig_in_emb,
        )
        return BuiltResource(
            value,
            "numpy",
            {
                "algorithm": "blockwise_selected_ranks",
                "k": plan.k,
                "requested_ks": list(plan.requested_ks),
                "membership_ks": list(plan.membership_ks),
                "block_count": block_count,
                "block_rows": plan.block_rows,
                "work_budget_bytes": plan.work_budget_bytes,
                "working_bytes": plan.working_bytes,
                "index_dtype": index_dtype.name,
                "original_neighbor_source": "cached_stable_knn",
                "original_rank_algorithm": "index_inverse_scatter",
                "embedded_rank_algorithm": "index_inverse_scatter",
                "orig_refinement": vars(x_stats),
                "emb_refinement": vars(y_stats),
                "original_distance_source": (
                    (
                        "shared_distance_matrix"
                        if orig_distance_matrix is not None
                        else "blockwise_geodesic"
                    )
                    if plan.geodesic
                    else "filtered_squared_euclidean"
                ),
                "embedded_distance_source": "filtered_squared_euclidean",
                "fused_metrics": list(plan.metric_ids),
            },
        )

    @classmethod
    def _rank_distance_block(
        cls,
        points: npt.NDArray,
        distance_matrix: npt.NDArray | None,
        start: int,
        stop: int,
        *,
        geodesic: bool,
    ) -> npt.NDArray:
        if distance_matrix is not None:
            return np.array(distance_matrix[start:stop], copy=True)
        if geodesic:
            if points.shape[1] < 2:
                raise ValueError(
                    "geodesic=True requires orig[:, 0] = longitude and "
                    "orig[:, 1] = latitude in radians"
                )
            return cls.geodesic_distance_block(points[start:stop], points)
        return cdist(points[start:stop], points)

    def build_neighbor_statistics(
        self,
        plan: NeighborStatisticsExecutionPlan,
        *,
        orig_knn: npt.NDArray,
        emb_knn: npt.NDArray,
    ) -> BuiltResource:
        """Compute shared exact LCMC and neighbor-dissimilarity statistics."""

        original_value = (
            orig_knn.indices if isinstance(orig_knn, NeighborRanking) else orig_knn
        )
        embedded_value = (
            emb_knn.indices if isinstance(emb_knn, NeighborRanking) else emb_knn
        )
        original = np.asarray(original_value)[:, : plan.k]
        embedded = np.asarray(embedded_value)[:, : plan.k]
        n_samples = original.shape[0]
        local_lcmc = {}
        global_lcmc = {}
        for k in plan.lcmc_ks:
            global_lcmc[k], local_lcmc[k] = overlap_scores(
                original[:, :k],
                embedded[:, :k],
                max_block_bytes=plan.work_budget_bytes,
            )

        neighbor_dissimilarity = {}
        nd_block_count = 0
        for k, mode in plan.nd_requests:
            sums = nd.energies(
                original[:, :k], embedded[:, :k], mode, block_rows=plan.block_rows
            )
            neighbor_dissimilarity[k, mode] = nd.score(sums, k)
            if k < n_samples - 1:
                nd_block_count += math.ceil(n_samples / plan.block_rows)

        value = NeighborStatistics(
            local_lcmc=local_lcmc,
            global_lcmc=global_lcmc,
            neighbor_dissimilarity=neighbor_dissimilarity,
        )
        return BuiltResource(
            value,
            "scipy",
            {
                "algorithm": "fused_neighbor_statistics",
                "k": plan.k,
                "lcmc_ks": list(plan.lcmc_ks),
                "neighbor_dissimilarity_ks": sorted({k for k, _ in plan.nd_requests}),
                "nd_requests": [
                    {"k": k, "graph_mode": mode} for k, mode in plan.nd_requests
                ],
                "block_count": nd_block_count,
                "block_rows": plan.block_rows,
                "working_bytes": plan.working_bytes,
                "fused_metrics": list(plan.metric_ids),
            },
        )

    @classmethod
    def stable_knn(
        cls,
        points: npt.NDArray,
        k: int,
        *,
        working_memory_bytes: int,
        geodesic: bool,
        distance_matrix: npt.NDArray | None = None,
        stats: RankStats | None = None,
    ) -> tuple[npt.NDArray, int, int]:
        n_samples = points.shape[0]
        bytes_per_row = n_samples * RANK_CELL_BYTES
        if working_memory_bytes < bytes_per_row:
            raise MemoryError("Stable kNN requires at least one distance row")
        block_rows = max(
            1,
            min(n_samples, working_memory_bytes // bytes_per_row),
        )
        if not geodesic:
            result, _ = neighbors(points, k, block_rows=block_rows, stats=stats)
        else:
            result = np.empty((n_samples, k), dtype=compact_index_dtype(n_samples))
            for start in range(0, n_samples, block_rows):
                stop = min(start + block_rows, n_samples)
                block = cls._rank_distance_block(
                    points, distance_matrix, start, stop, geodesic=True
                )
                for i, values in enumerate(block, start):
                    values[i] = np.inf
                    result[i] = np.argsort(values, kind="stable")[:k]
        return result, math.ceil(n_samples / block_rows), block_rows

    @classmethod
    def selected_distances(
        cls,
        points: npt.NDArray,
        indices: npt.NDArray,
        start: int,
        stop: int,
        *,
        geodesic: bool,
    ) -> npt.NDArray:
        centers = np.asarray(points[start:stop], dtype=np.float64)
        selected = np.asarray(points[indices], dtype=np.float64)
        if geodesic:
            if points.shape[1] < 2:
                raise ValueError(
                    "geodesic=True requires orig[:, 0] = longitude and "
                    "orig[:, 1] = latitude in radians"
                )
            center_longitude = centers[:, None, 0]
            center_latitude = centers[:, None, 1]
            selected_longitude = selected[:, :, 0]
            selected_latitude = selected[:, :, 1]
            cosine = np.sin(center_latitude) * np.sin(selected_latitude) + np.cos(
                center_latitude
            ) * np.cos(selected_latitude) * np.cos(
                np.abs(selected_longitude - center_longitude)
            )
            return np.arccos(np.clip(cosine, -1.0, 1.0))
        selected -= centers[:, None, :]
        return np.sqrt(np.einsum("ijk,ijk->ij", selected, selected))

    @staticmethod
    def _pair_distances(
        distance_matrix: npt.NDArray | None,
        condensed_pairs: npt.NDArray | None,
    ) -> npt.NDArray:
        if condensed_pairs is not None:
            return np.asarray(condensed_pairs)
        if distance_matrix is None:
            raise RuntimeError(
                "Ordered pair resources require a dense or condensed distance source"
            )
        matrix = np.asarray(distance_matrix)
        return matrix[np.triu_indices(matrix.shape[0], k=1)]

    @staticmethod
    def _matrix_pair_blocks(
        orig_distance_matrix: npt.NDArray,
        emb_distance_matrix: npt.NDArray,
        block_rows: int,
    ) -> Iterator[tuple[npt.NDArray, npt.NDArray]]:
        n_samples = orig_distance_matrix.shape[0]
        for left_start in range(0, n_samples, block_rows):
            left_stop = min(left_start + block_rows, n_samples)
            for right_start in range(left_start, n_samples, block_rows):
                right_stop = min(right_start + block_rows, n_samples)
                if left_start == right_start:
                    for row in range(left_start, left_stop):
                        if row + 1 < right_stop:
                            yield (
                                orig_distance_matrix[row, row + 1 : right_stop],
                                emb_distance_matrix[row, row + 1 : right_stop],
                            )
                else:
                    yield (
                        orig_distance_matrix[
                            left_start:left_stop, right_start:right_stop
                        ],
                        emb_distance_matrix[
                            left_start:left_stop, right_start:right_stop
                        ],
                    )

    @staticmethod
    def _condensed_pair_blocks(
        orig_condensed: npt.NDArray,
        emb_condensed: npt.NDArray,
        chunk_pairs: int,
    ) -> Iterator[tuple[npt.NDArray, npt.NDArray]]:
        for start in range(0, orig_condensed.size, chunk_pairs):
            stop = min(start + chunk_pairs, orig_condensed.size)
            yield orig_condensed[start:stop], emb_condensed[start:stop]

    @classmethod
    def _stream_pair_blocks(
        cls,
        orig: npt.NDArray,
        emb: npt.NDArray,
        block_rows: int,
        *,
        geodesic: bool,
        check_short: bool = False,
    ) -> Iterator[tuple[npt.NDArray, npt.NDArray]]:
        n_samples = orig.shape[0]
        for left_start in range(0, n_samples, block_rows):
            left_stop = min(left_start + block_rows, n_samples)
            orig_left = orig[left_start:left_stop]
            emb_left = emb[left_start:left_stop]
            for right_start in range(left_start, n_samples, block_rows):
                right_stop = min(right_start + block_rows, n_samples)
                if left_start == right_start:
                    orig_distances = cls.condensed_distances(
                        orig_left, geodesic=geodesic
                    )
                    emb_distances = scipy_pdist(emb_left)
                    if check_short:
                        if not geodesic:
                            stress.repair_short_lengths(orig_distances, orig_left)
                        stress.repair_short_lengths(emb_distances, emb_left)
                else:
                    orig_right = orig[right_start:right_stop]
                    emb_right = emb[right_start:right_stop]
                    orig_distances = (
                        cls.geodesic_distance_block(orig_left, orig_right)
                        if geodesic
                        else cdist(orig_left, orig_right)
                    )
                    emb_distances = cdist(emb_left, emb_right)
                    if check_short:
                        if not geodesic:
                            stress.repair_short_lengths(
                                orig_distances, orig_left, orig_right
                            )
                        stress.repair_short_lengths(emb_distances, emb_left, emb_right)
                yield orig_distances, emb_distances

    @classmethod
    def condensed_distances(
        cls,
        points: npt.NDArray,
        *,
        geodesic: bool,
    ) -> npt.NDArray:
        if not geodesic:
            return scipy_pdist(points)
        if points.shape[1] < 2:
            raise ValueError(
                "geodesic=True requires orig[:, 0] = longitude and "
                "orig[:, 1] = latitude in radians"
            )
        result = np.empty(points.shape[0] * (points.shape[0] - 1) // 2)
        offset = 0
        for left in range(points.shape[0] - 1):
            for right in range(left + 1, points.shape[0]):
                result[offset] = cls.geodesic_distance(
                    points[left, 1],
                    points[left, 0],
                    points[right, 1],
                    points[right, 0],
                )
                offset += 1
        return result

    @classmethod
    def geodesic_distance_block(
        cls,
        left_points: npt.NDArray,
        right_points: npt.NDArray,
    ) -> npt.NDArray:
        result = np.empty((left_points.shape[0], right_points.shape[0]))
        for left in range(left_points.shape[0]):
            for right in range(right_points.shape[0]):
                result[left, right] = cls.geodesic_distance(
                    left_points[left, 1],
                    left_points[left, 0],
                    right_points[right, 1],
                    right_points[right, 0],
                )
        return result

    @staticmethod
    def geodesic_distance(phi1, lambda1, phi2, lambda2) -> float:
        cosine = math.sin(phi1) * math.sin(phi2) + math.cos(phi1) * math.cos(
            phi2
        ) * math.cos(abs(lambda2 - lambda1))
        return math.acos(float(np.clip(cosine, -1.0, 1.0)))

    @classmethod
    def pairwise_geodesic_distance_matrix(cls, points: npt.NDArray) -> npt.NDArray:
        if points.shape[1] < 2:
            raise ValueError(
                "geodesic=True requires orig[:, 0] = longitude and "
                "orig[:, 1] = latitude in radians"
            )
        data_len = len(points)
        distance_matrix = np.zeros((data_len, data_len))
        for left in range(data_len):
            for right in range(left + 1, data_len):
                distance_matrix[left, right] = distance_matrix[right, left] = (
                    cls.geodesic_distance(
                        points[left, 1],
                        points[left, 0],
                        points[right, 1],
                        points[right, 0],
                    )
                )
        return distance_matrix
