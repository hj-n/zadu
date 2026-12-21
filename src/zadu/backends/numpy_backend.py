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
from zadu.kernels import (
    PairAccumulator,
    dtm,
    isotonic,
    kl,
    nd,
    pair_ranks,
    pearson,
    ranking,
    spearman,
    stress,
    topographic,
)
from zadu.kernels.lcmc import overlap_scores
from zadu.kernels.ranking import RANK_CELL_BYTES, RankStats, neighbors, rank_queries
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
        check_short: bool = False,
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
            if not geodesic and working_memory_bytes is not None:
                grid = pair_ranks.grid_condensed(points, working_memory_bytes)
                if grid is not None:
                    value, rows = grid
                    return BuiltResource(
                        value,
                        "numpy",
                        dict(
                            distance_method="integer_grid",
                            block_rows=rows,
                            working_bytes=8 * len(points) * (rows + 1),
                        ),
                    )
            value = self.condensed_distances(points, geodesic=geodesic)
            return BuiltResource(
                value,
                "scipy",
                dict(distance_method="geodesic" if geodesic else "pdist"),
            )
        if key.kind is ResourceKind.PAIR_ORDER:
            if distance_matrix is not None or condensed_pairs is not None:
                distances = self._pair_distances(distance_matrix, condensed_pairs)
            elif geodesic:
                distances = self.condensed_distances(points, geodesic=True)
            else:
                distances = pair_ranks.condensed(points)
            if (
                check_short
                and distance_matrix is None
                and condensed_pairs is None
                and not geodesic
            ):
                stress.repair_short_lengths(distances, points)
            if not np.isfinite(distances).all():
                raise ValueError("Ordered pair distances must be finite")
            index_dtype = compact_index_dtype(distances.size)
            indices, ordered, method = pair_ranks.order(distances)
            indices = indices.astype(index_dtype, copy=False)
            value = PairOrder(
                indices=indices,
                sorted_ranks=pair_ranks.midranks(ordered),
                min_distance=float(ordered[0]),
                max_distance=float(ordered[-1]),
            )
            return BuiltResource(
                value,
                "numpy",
                {
                    "pair_count": distances.size,
                    "ordering": method,
                    "ranks": "sorted_midranks",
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

    @staticmethod
    def build_triangular_profiles(keys, points, working_bytes, *, condensed_pairs=None):
        sigmas = tuple(k.parameter for k in keys if k.kind is ResourceKind.DENSITY)
        masses = tuple(k.parameter for k in keys if k.kind is ResourceKind.CHAZAL)
        result = dtm.triangular_profiles(
            points,
            sigmas,
            masses,
            working_bytes,
            cdist,
            condensed_pairs=condensed_pairs,
        )
        if result is None:
            return None
        densities, profiles, details = result
        return [
            (
                BuiltResource(
                    densities[k.parameter],
                    "scipy" if details["distance_method"] == "cdist" else "numpy",
                    dict(details, sigma=k.parameter),
                )
                if k.kind is ResourceKind.DENSITY
                else BuiltResource(
                    profiles[k.parameter], "numpy", dict(details, mass=k.parameter)
                )
            )
            for k in keys
        ]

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
        """Build all requested Gaussian densities from shared distances."""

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
                "numpy" if details["distance_method"] == "integer_grid" else "scipy",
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
        method = "geodesic"
        workspace = block_rows * bytes_per_row
        if not geodesic:
            points, exponent, distance = dtm.euclidean(points, cdist)
            method = "cdist" if distance is cdist else "hypot"
            if (
                distance is cdist
                and block_rows >= 32
                and ranking.can_use_grid_tiles(points)
            ):
                # Reserve the norms while the distance and kernel blocks coexist.
                method = "integer_grid"
                block_rows -= 1
                workspace = block_rows * bytes_per_row + 8 * n_samples

        def blocks(triangular):
            if method == "integer_grid":
                yield from dtm.grid_distances(points, block_rows, triangular=triangular)
                return
            for start in range(0, n_samples, block_rows):
                left = points[start : start + block_rows]
                if geodesic:
                    block = cls.geodesic_distance_block(left, points)
                    np.fill_diagonal(block[:, start:], 0)
                    yield start, block
                    del block
                else:
                    yield start, distance(
                        left, points[start:] if triangular else points
                    )

        maximum = 0.0
        block_count = 0
        retained = None
        for _, distances in blocks(triangular=True):
            peak = float(np.max(distances))
            if not np.isfinite(peak):
                raise ValueError("Density-based measures require finite distances")
            maximum = max(maximum, peak)
            block_count += 1
            if block_rows == n_samples:
                retained = distances
            del distances
        if maximum <= 0:
            raise ValueError(
                "Density-based measures are undefined when all pairwise "
                "distances are zero"
            )

        values = {sigma: np.empty(n_samples, dtype=np.float64) for sigma in sigmas}
        rows = [(0, retained)] if retained is not None else blocks(triangular=False)
        for start, relative in rows:
            stop = start + len(relative)
            relative /= maximum
            kernel = relative if len(sigmas) == 1 else np.empty_like(relative)
            for sigma in sigmas:
                pdist.gaussian_kernel(relative, sigma, kernel)
                values[sigma][start:stop] = np.sum(kernel, axis=1)
            del kernel, relative

        for density in values.values():
            density /= np.sum(density)
        return values, {
            "algorithm": (
                "single_block_gaussian_density"
                if retained is not None
                else "blockwise_two_pass_gaussian_density"
            ),
            "source": "points",
            "distance_passes": 1 if retained is not None else 2,
            "block_rows": block_rows,
            "block_count": block_count,
            "working_bytes": workspace,
            "distance_method": method,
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
            if set(plan.metric_ids) & {"stress", "scale_normalized_stress"}:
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
                    check_short=accumulator.needs_stress or accumulator.needs_scale,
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
        if accumulator.needs_scale:
            statistics = replace(
                statistics, fitted_stress=stress.fit(statistics, pair_blocks())
            )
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
                + int(accumulator.needs_scale)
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

            if plan.stress_ties:
                if not geodesic:
                    orig = stress.scale_points(orig, stress.point_exponent(orig))
                emb = stress.scale_points(emb, stress.point_exponent(emb))
            elif set(plan.ordered_metric_ids) == {"spearman_rho"}:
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

        # Gather once. Stress may reorder this copy within original ties
        # only after the pairwise correspondence for Spearman has been used.
        ordered_emb = pair_ranks.gather(emb_distances, pair_order.indices)
        spearman_rho = None
        if "spearman_rho" in plan.ordered_metric_ids:
            if pair_order.min_distance == pair_order.max_distance:
                raise ValueError(
                    "Spearman correlation is undefined for constant distances"
                )
            spearman.validate_distances(emb_distances)
            spearman_rho = spearman.ordered_correlation(
                pair_order.sorted_ranks, ordered_emb
            )

        fitted, blocks = {}, {}
        if plan.stress_ties:
            if pair_order.max_distance <= 0:
                raise ValueError(
                    "Non-metric stress is undefined when all pairwise distances are zero"
                )
            fitted, blocks = isotonic.scores(
                pair_order.sorted_ranks,
                ordered_emb,
                plan.stress_ties,
            )

        statistics = OrderedPairStatistics(
            spearman_rho=spearman_rho,
            non_metric_stress=fitted.get("secondary"),
            primary_stress=fitted.get("primary"),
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
                "ties": list(plan.stress_ties),
                "pava_blocks": blocks,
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

        # A distance tile is at most 2*k doubles per row. Only the
        # gather path allocates a k x dimension array per anchor.
        def workspace_width(points, geodesic):
            if not geodesic and topographic.uses_distance_tile(points, plan.k):
                return 1
            return points.shape[1]

        maximum_dimension = max(
            workspace_width(orig, plan.geodesic), workspace_width(emb, False)
        )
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
        scores = topographic.scores(
            orig,
            emb,
            orig_indices,
            emb_indices,
            block_rows,
            geodesic=self.selected_distances if plan.geodesic else None,
        )
        totals = np.full(plan.k, np.nan, dtype=np.float64)
        for requested_k in plan.requested_ks:
            totals[requested_k - 1] = scores[requested_k - 1]
        block_count = math.ceil(len(orig) / block_rows)
        statistics = TopographicProductStatistics(
            scores=totals,
            n=len(orig),
            block_count=block_count,
            block_rows=block_rows,
        )
        return BuiltResource(
            statistics,
            "numpy",
            {
                "algorithm": "blockwise_selected_distances",
                "n": len(orig),
                "ties": "index",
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
        comparisons: RankComparisons | None = None,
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
        x_stats, y_stats = RankStats(), RankStats()
        penalties = expected_penalties(
            orig,
            emb,
            ks,
            ca_ks=ca_ks,
            labels=labels,
            work_bytes=work_bytes,
            distance_block=self.geodesic_distance_block if geodesic else None,
            comparisons=comparisons,
            x_stats=x_stats,
            y_stats=y_stats,
        )
        details.update(orig_refinement=vars(x_stats), emb_refinement=vars(y_stats))
        return BuiltResource(penalties, "numpy", details)

    @staticmethod
    def _rank_buffers(plan, orig_knn):
        n = len(orig_knn)
        shape = (n, plan.k)
        dtype = compact_index_dtype(n)
        return RankComparisons(
            orig_indices=np.asarray(orig_knn)[:, : plan.k],
            emb_indices=np.empty(shape, dtype=dtype),
            orig_ranks_of_emb=np.empty(shape, dtype=dtype),
            emb_ranks_of_orig=np.empty(shape, dtype=dtype),
            emb_in_orig={},
            orig_in_emb={},
        )

    def build_shared_ranks(self, orig, emb, key, plan, *, orig_knn, labels, work_bytes):
        """One distance traversal, separate expected and index tie rules."""
        value = self._rank_buffers(plan, orig_knn)
        penalties = self.build_expected_tnc(
            orig,
            emb,
            key.ks,
            ca_ks=key.ca_ks,
            labels=labels,
            work_bytes=work_bytes,
            geodesic=False,
            comparisons=value,
        )
        penalties.details["shared_with"] = "rank_comparisons"
        ranks = self._finish_ranks(plan, value, None, penalties.details)
        ranks.details.update(
            shared_with="expected_tnc", algorithm="shared_selected_ranks"
        )
        return penalties, ranks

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

        value = self._rank_buffers(plan, orig_knn)
        orig_indices, emb_indices = value.orig_indices, value.emb_indices
        orig_ranks_of_emb = value.orig_ranks_of_emb
        emb_ranks_of_orig = value.emb_ranks_of_orig
        # Always rank Euclidean coordinates from their input values. A rounded
        # matrix built for a different metric must not alter this ordering.
        x_stats, y_stats = RankStats(), RankStats()
        for i, query in enumerate(rank_queries(emb, plan.k, plan.block_rows, y_stats)):
            emb_indices[i] = query.row.indices[: plan.k]
            emb_ranks_of_orig[i] = query.lookup(
                orig_indices[i], plan.k, intervals=False
            )[0]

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
            for i, query in enumerate(
                rank_queries(orig, plan.k, plan.block_rows, x_stats, prefix=False)
            ):
                orig_ranks_of_emb[i] = query.lookup(
                    emb_indices[i], plan.k, intervals=False
                )[0]

        return self._finish_ranks(
            plan,
            value,
            orig_distance_matrix,
            {
                "orig_refinement": vars(x_stats),
                "emb_refinement": vars(y_stats),
                "block_rows": plan.block_rows,
                "block_count": block_count,
                "working_bytes": plan.working_bytes,
            },
        )

    @staticmethod
    def _finish_ranks(plan, value, orig_distance_matrix, traversal):
        orig_indices, emb_indices = value.orig_indices, value.emb_indices
        emb_in_orig, orig_in_emb = value.emb_in_orig, value.orig_in_emb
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

        def algorithm(stats):
            if stats["histogram_rows"]:
                return "selected_histogram"
            if stats["selected_rows"]:
                return "selected_counts"
            return "index_inverse_scatter"

        return BuiltResource(
            value,
            "numpy",
            {
                "algorithm": "blockwise_selected_ranks",
                "k": plan.k,
                "requested_ks": list(plan.requested_ks),
                "membership_ks": list(plan.membership_ks),
                "block_count": traversal["block_count"],
                "block_rows": traversal["block_rows"],
                "work_budget_bytes": plan.work_budget_bytes,
                "working_bytes": traversal["working_bytes"],
                "index_dtype": emb_indices.dtype.name,
                "original_neighbor_source": "cached_stable_knn",
                "original_rank_algorithm": algorithm(traversal["orig_refinement"]),
                "embedded_rank_algorithm": algorithm(traversal["emb_refinement"]),
                "orig_refinement": traversal["orig_refinement"],
                "emb_refinement": traversal["emb_refinement"],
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
