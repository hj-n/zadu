"""Deterministic planning and deduplication of exact metric resources."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from zadu.kernels.nd import NEIGHBOR_PRODUCT_BYTES_PER_CELL
from zadu.kernels.ranking import RANK_CELL_BYTES
from zadu.kernels.snc import GRAPH_BYTES_PER_CELL, ITERATION_BYTES_PER_CELL
from zadu.kernels.tnc import EXPECTED_CELL_BYTES

from .resources import (
    PairStrategy,
    ResourceKey,
    ResourceKind,
    ResourceRequest,
    ResourceRequirement,
    Space,
    compact_index_dtype,
)

if TYPE_CHECKING:
    from .resolve import ResolvedMetric


DEFAULT_PAIR_CACHE_BYTES = 256 * 1024**2
DEFAULT_PAIR_WORK_BYTES = 64 * 1024**2
PAIR_WORK_BYTES_PER_CELL = 64
CONDENSED_WORK_BYTES_PER_PAIR = 48
ORDERED_WORK_BYTES_PER_PAIR = 64
EXTERNAL_ORDER_WORK_BYTES_PER_PAIR = 64
DENSITY_WORK_BYTES_PER_CELL = 16
PROFILE_KINDS = (
    ResourceKind.DENSITY,
    ResourceKind.CHAZAL,
    ResourceKind.CONDITIONAL,
    ResourceKind.KL_OUTPUT,
)
# Binary merges stay inside the compiled NumPy/Numba kernel. Wider fan-in falls
# back to a Python heap operation for every pair record and is substantially
# slower even though it needs fewer passes over the temporary files.
EXTERNAL_MERGE_FAN_IN = 2
DEFAULT_RESOURCE_WORK_BYTES = 64 * 1024**2
KNN_WORK_BYTES_PER_CELL = 32
TOPOGRAPHIC_WORK_BYTES_PER_SELECTED_DISTANCE = 16
SELECTED_RANK_WORK_BYTES_PER_CELL = 24
RANK_WORK_BYTES_PER_COMPARISON = 1
NEIGHBOR_WORK_BYTES_PER_COMPARISON = 1
NEIGHBOR_GRAPH_BYTES_PER_EDGE = 16
MLX_PAIRWISE_WORK_ARRAYS = 4
MLX_NEIGHBOR_FLOAT_WORK_ARRAYS = 4
MLX_KNN_INDEX_WORK_ARRAYS = 2
MLX_RANKING_INDEX_WORK_ARRAYS = 4
TORCH_KNN_INDEX_WORK_ARRAYS = 2
TORCH_RANKING_INDEX_WORK_ARRAYS = 4


@dataclass(frozen=True, slots=True)
class ResourceBinding:
    requirement: ResourceRequirement
    requests: tuple[ResourceRequest, ...]


@dataclass(frozen=True, slots=True)
class MetricPlan:
    metric_id: str
    resolved: ResolvedMetric
    bindings: tuple[ResourceBinding, ...]


@dataclass(frozen=True, slots=True)
class PairExecutionPlan:
    strategy: PairStrategy
    statistics_key: ResourceKey | None
    ordered_statistics_key: ResourceKey | None
    order_key: ResourceKey | None
    original_source_key: ResourceKey | None
    embedded_source_key: ResourceKey | None
    pair_count: int
    block_rows: int | None
    chunk_pairs: int | None
    working_bytes: int
    metric_ids: tuple[str, ...]
    ordered_metric_ids: tuple[str, ...]
    temporary_directory: str | None = None
    temporary_budget_bytes: int | None = None
    planned_temporary_bytes: int = 0
    merge_fan_in: int = EXTERNAL_MERGE_FAN_IN
    stress_ties: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TopographicExecutionPlan:
    statistics_key: ResourceKey
    original_knn_key: ResourceKey
    embedded_knn_key: ResourceKey
    k: int
    block_rows: int
    work_budget_bytes: int
    working_bytes: int
    metric_ids: tuple[str, ...]
    requested_ks: tuple[int, ...]
    geodesic: bool


@dataclass(frozen=True, slots=True)
class RankComparisonExecutionPlan:
    statistics_key: ResourceKey
    original_knn_key: ResourceKey
    k: int
    membership_ks: tuple[int, ...]
    requested_ks: tuple[int, ...]
    block_rows: int
    work_budget_bytes: int
    working_bytes: int
    metric_ids: tuple[str, ...]
    geodesic: bool
    fixed_working_bytes: int = 0


@dataclass(frozen=True, slots=True)
class NeighborStatisticsExecutionPlan:
    statistics_key: ResourceKey
    original_knn_key: ResourceKey
    embedded_knn_key: ResourceKey
    k: int
    lcmc_ks: tuple[int, ...]
    nd_requests: tuple[tuple[int, str], ...]
    block_rows: int
    work_budget_bytes: int
    working_bytes: int
    metric_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SNCExecutionPlan:
    requested_workers: dict[int, int]
    effective_workers: dict[int, int]
    graph_bytes: dict[int, int]
    iteration_bytes: dict[int, int]
    metric_working_bytes: dict[int, int]
    working_bytes: int


@dataclass(slots=True)
class ExecutionPlan:
    resources: tuple[ResourceKey, ...]
    metric_plans: tuple[MetricPlan, ...]
    request_to_key: dict[ResourceRequest, ResourceKey]
    consumers: dict[ResourceKey, tuple[int, ...]]
    estimated_cache_bytes: int
    original_cache_bytes: int
    per_embedding_peak_bytes: int
    planned_peak_bytes: int
    memory_budget_bytes: int | None
    pair_plan: PairExecutionPlan | None
    topographic_plan: TopographicExecutionPlan | None
    rank_comparison_plan: RankComparisonExecutionPlan | None
    neighbor_statistics_plan: NeighborStatisticsExecutionPlan | None
    snc_plan: SNCExecutionPlan | None
    resource_working_bytes: dict[ResourceKey, int]
    release_after_prepare: dict[Space, tuple[ResourceKey, ...]]
    metric_working_bytes: dict[int, int] = field(default_factory=dict)

    def resolve(self, request: ResourceRequest) -> ResourceKey:
        return self.request_to_key[request]

    def resources_for(self, space: Space) -> tuple[ResourceKey, ...]:
        return tuple(key for key in self.resources if key.space is space)


def build_execution_plan(
    metrics: tuple[ResolvedMetric, ...],
    *,
    n_samples: int,
    original_dimension: int,
    memory_budget: int | None = None,
    geodesic: bool = False,
    backend: str = "numpy",
    resource_dtype_bytes: int = np.dtype(np.float64).itemsize,
    provider_working_memory: (
        Callable[[ResourceKey, int, int], int | None] | None
    ) = None,
    pair_order_strategy: str = "auto",
    temporary_directory: str | None = None,
    temporary_budget: int | None = None,
) -> ExecutionPlan:
    """Build one deterministic plan and collapse compatible kNN requests."""

    metric_plans = []
    all_requests: list[ResourceRequest] = []
    for metric in metrics:
        bindings = []
        for requirement in metric.requirements:
            k = metric.params["k"] if requirement.uses_k else None
            parameter = (
                metric.params[requirement.parameter_name]
                if requirement.parameter_name is not None
                else None
            )
            requests = tuple(
                ResourceRequest(
                    requirement.kind,
                    space,
                    k,
                    parameter,
                    class_aware=requirement.class_aware,
                )
                for space in requirement.spaces
            )
            bindings.append(ResourceBinding(requirement, requests))
            all_requests.extend(requests)
        metric_plans.append(MetricPlan(metric.definition.id, metric, tuple(bindings)))

    maxima: dict[tuple[ResourceKind, Space], int] = {}
    requested_pairs = {(request.kind, request.space) for request in all_requests}
    for request in all_requests:
        if request.k is not None:
            pair = (request.kind, request.space)
            maxima[pair] = max(maxima.get(pair, -1), request.k)

    rank_comparison_k = maxima.get((ResourceKind.RANK_COMPARISONS, Space.PAIRED), -1)
    if rank_comparison_k >= 0:
        pair = (ResourceKind.STABLE_KNN, Space.ORIGINAL)
        requested_pairs.add(pair)
        maxima[pair] = max(maxima.get(pair, -1), rank_comparison_k)

    neighbor_statistics_k = maxima.get(
        (ResourceKind.NEIGHBOR_STATISTICS, Space.PAIRED), -1
    )
    if neighbor_statistics_k >= 0:
        for space in (Space.ORIGINAL, Space.EMBEDDED):
            pair = (ResourceKind.KNN, space)
            requested_pairs.add(pair)
            maxima[pair] = max(maxima.get(pair, -1), neighbor_statistics_k)

    # NumPy implements both requests with the very same index ordering. Collapse
    # widths before estimating memory as well as allocating the concrete keys.
    # Other providers must first demonstrate equivalent semantics for both kinds.
    shared_prefixes = set()
    if backend == "numpy":
        for space in (Space.ORIGINAL, Space.EMBEDDED):
            ordinary = (ResourceKind.KNN, space)
            stable = (ResourceKind.STABLE_KNN, space)
            if (
                ordinary in maxima
                and stable in maxima
                and (ResourceKind.NEIGHBOR_RANKING, space) not in maxima
            ):
                maxima[ordinary] = max(maxima[ordinary], maxima.pop(stable))
                shared_prefixes.add(space)

    pair_count = n_samples * (n_samples - 1) // 2
    has_pair_statistics = (
        ResourceKind.PAIR_STATISTICS,
        Space.PAIRED,
    ) in requested_pairs
    has_ordered_pair_statistics = (
        ResourceKind.ORDERED_PAIR_STATISTICS,
        Space.PAIRED,
    ) in requested_pairs
    has_pair_resources = has_pair_statistics or has_ordered_pair_statistics

    def widths(*aliases: str) -> tuple[int, ...]:
        return tuple(
            sorted(
                {
                    metric.params["k"]
                    for metric in metrics
                    if metric.definition.alias in aliases
                }
            )
        )

    # Both index measures use positive rank excess directly.
    rank_membership_ks: tuple[int, ...] = ()
    expected = [r for r in all_requests if r.kind is ResourceKind.EXPECTED_TNC]
    expected_key = (
        ResourceKey(
            ResourceKind.EXPECTED_TNC,
            Space.PAIRED,
            ks=tuple(sorted({r.k for r in expected if not r.class_aware})),
            ca_ks=tuple(sorted({r.k for r in expected if r.class_aware})),
        )
        if expected
        else None
    )
    lcmc_ks = widths("lcmc")
    nd_requests = tuple(
        sorted(
            {
                (metric.params["k"], metric.params["graph_mode"])
                for metric in metrics
                if metric.definition.alias == "nd"
            }
        )
    )
    non_pair_cache_bytes = _estimate_non_pair_cache_bytes(
        all_requests,
        maxima,
        expected_key=expected_key,
        n_samples=n_samples,
        rank_membership_ks=rank_membership_ks,
        lcmc_ks=lcmc_ks,
        nd_requests=nd_requests,
    )
    pair_strategy = None
    if has_pair_resources:
        dense_for_compatibility = geodesic
        condensed_bytes = 2 * pair_count * np.dtype(np.float64).itemsize
        pair_index_bytes = compact_index_dtype(pair_count).itemsize
        ordered_in_memory_peak = pair_count * (
            np.dtype(np.float64).itemsize
            + pair_index_bytes
            + np.dtype(np.float64).itemsize
            + ORDERED_WORK_BYTES_PER_PAIR
        )
        external_requested = (
            has_ordered_pair_statistics and pair_order_strategy == "external"
        )
        external_needed = (
            has_ordered_pair_statistics
            and pair_order_strategy == "auto"
            and temporary_budget is not None
            and memory_budget is not None
            and ordered_in_memory_peak + non_pair_cache_bytes > memory_budget
        )
        if external_requested or external_needed:
            pair_strategy = PairStrategy.EXTERNAL
        elif dense_for_compatibility:
            pair_strategy = PairStrategy.DENSE
        elif has_ordered_pair_statistics:
            # Exact rank and isotonic metrics require all pairs to be materialized.
            pair_strategy = PairStrategy.CONDENSED
        elif memory_budget is None:
            pair_strategy = (
                PairStrategy.CONDENSED
                if condensed_bytes <= DEFAULT_PAIR_CACHE_BYTES
                else PairStrategy.STREAMING
            )
        else:
            pair_strategy = (
                PairStrategy.CONDENSED
                if condensed_bytes
                + non_pair_cache_bytes
                + CONDENSED_WORK_BYTES_PER_PAIR
                <= memory_budget
                else PairStrategy.STREAMING
            )

    resources = []
    canonical_by_pair: dict[tuple[ResourceKind, Space], ResourceKey] = {}
    parameterized_keys: dict[ResourceRequest, ResourceKey] = {}
    for space in (Space.ORIGINAL, Space.EMBEDDED):
        distance_pair = (ResourceKind.DISTANCE_MATRIX, space)
        if distance_pair in requested_pairs or pair_strategy is PairStrategy.DENSE:
            key = ResourceKey(ResourceKind.DISTANCE_MATRIX, space)
            resources.append(key)
            canonical_by_pair[distance_pair] = key
        elif pair_strategy is PairStrategy.CONDENSED and (
            # For ordered scores the NumPy provider can compute a transient
            # original vector inside PAIR_ORDER. Native providers must build
            # it explicitly, otherwise adding Stress changes distance ties.
            space is Space.EMBEDDED
            or has_pair_statistics
            or backend in {"mlx", "torch"}
        ):
            condensed_pair = (ResourceKind.CONDENSED_PAIRS, space)
            key = ResourceKey(ResourceKind.CONDENSED_PAIRS, space)
            resources.append(key)
            canonical_by_pair[condensed_pair] = key

        for kind in PROFILE_KINDS:
            requests = {r for r in all_requests if r.kind is kind and r.space is space}
            for request in sorted(requests, key=lambda r: r.parameter):
                key = ResourceKey(kind, space, parameter=request.parameter)
                resources.append(key)
                parameterized_keys[request] = key

        ranking_pair = (ResourceKind.NEIGHBOR_RANKING, space)
        knn_pair = (ResourceKind.KNN, space)
        ranking_k = maxima.get(ranking_pair, -1)
        knn_k = maxima.get(knn_pair, -1)
        if ranking_k >= 0:
            key = ResourceKey(
                ResourceKind.NEIGHBOR_RANKING, space, max(ranking_k, knn_k)
            )
            resources.append(key)
            canonical_by_pair[ranking_pair] = key
            canonical_by_pair[knn_pair] = key
        elif knn_k >= 0:
            key = ResourceKey(ResourceKind.KNN, space, knn_k)
            resources.append(key)
            canonical_by_pair[knn_pair] = key

        stable_knn_pair = (ResourceKind.STABLE_KNN, space)
        stable_knn_k = maxima.get(stable_knn_pair, -1)
        if stable_knn_k >= 0:
            key = ResourceKey(ResourceKind.STABLE_KNN, space, stable_knn_k)
            resources.append(key)
            canonical_by_pair[stable_knn_pair] = key
        elif space in shared_prefixes:
            canonical_by_pair[stable_knn_pair] = canonical_by_pair[knn_pair]

    order_key = None
    if has_ordered_pair_statistics and pair_strategy is not PairStrategy.EXTERNAL:
        order_key = ResourceKey(ResourceKind.PAIR_ORDER, Space.ORIGINAL)
        resources.append(order_key)

    statistics_key = None
    if has_pair_statistics:
        statistics_key = ResourceKey(ResourceKind.PAIR_STATISTICS, Space.PAIRED)
        resources.append(statistics_key)
        canonical_by_pair[(ResourceKind.PAIR_STATISTICS, Space.PAIRED)] = statistics_key

    ordered_statistics_key = None
    if has_ordered_pair_statistics:
        ordered_statistics_key = ResourceKey(
            ResourceKind.ORDERED_PAIR_STATISTICS,
            Space.PAIRED,
        )
        resources.append(ordered_statistics_key)
        canonical_by_pair[(ResourceKind.ORDERED_PAIR_STATISTICS, Space.PAIRED)] = (
            ordered_statistics_key
        )

    topographic_k = maxima.get(
        (ResourceKind.TOPOGRAPHIC_PRODUCT_STATISTICS, Space.PAIRED),
        -1,
    )
    topographic_statistics_key = None
    if topographic_k >= 0:
        topographic_statistics_key = ResourceKey(
            ResourceKind.TOPOGRAPHIC_PRODUCT_STATISTICS,
            Space.PAIRED,
            topographic_k,
        )
        resources.append(topographic_statistics_key)
        canonical_by_pair[
            (ResourceKind.TOPOGRAPHIC_PRODUCT_STATISTICS, Space.PAIRED)
        ] = topographic_statistics_key

    if expected_key is not None:
        resources.append(expected_key)
        canonical_by_pair[(expected_key.kind, expected_key.space)] = expected_key
    rank_comparison_statistics_key = None
    if rank_comparison_k >= 0:
        rank_comparison_statistics_key = ResourceKey(
            ResourceKind.RANK_COMPARISONS,
            Space.PAIRED,
            rank_comparison_k,
        )
        resources.append(rank_comparison_statistics_key)
        canonical_by_pair[(ResourceKind.RANK_COMPARISONS, Space.PAIRED)] = (
            rank_comparison_statistics_key
        )

    neighbor_statistics_key = None
    if neighbor_statistics_k >= 0:
        neighbor_statistics_key = ResourceKey(
            ResourceKind.NEIGHBOR_STATISTICS,
            Space.PAIRED,
            neighbor_statistics_k,
        )
        resources.append(neighbor_statistics_key)
        canonical_by_pair[(ResourceKind.NEIGHBOR_STATISTICS, Space.PAIRED)] = (
            neighbor_statistics_key
        )

    request_to_key = {
        request: (
            parameterized_keys[request]
            if request.kind in PROFILE_KINDS
            else canonical_by_pair[(request.kind, request.space)]
        )
        for request in all_requests
    }
    consumer_sets: dict[ResourceKey, set[int]] = {key: set() for key in resources}
    for metric_index, metric_plan in enumerate(metric_plans):
        for binding in metric_plan.bindings:
            for request in binding.requests:
                consumer_sets[request_to_key[request]].add(metric_index)

    pair_consumers = set() if statistics_key is None else consumer_sets[statistics_key]
    ordered_pair_consumers = (
        set()
        if ordered_statistics_key is None
        else consumer_sets[ordered_statistics_key]
    )
    all_pair_consumers = pair_consumers | ordered_pair_consumers
    original_source_key = None
    embedded_source_key = None
    if pair_strategy is PairStrategy.DENSE:
        original_source_key = canonical_by_pair[
            (ResourceKind.DISTANCE_MATRIX, Space.ORIGINAL)
        ]
        embedded_source_key = canonical_by_pair[
            (ResourceKind.DISTANCE_MATRIX, Space.EMBEDDED)
        ]
    elif pair_strategy is PairStrategy.CONDENSED:
        original_source_key = canonical_by_pair.get(
            (ResourceKind.CONDENSED_PAIRS, Space.ORIGINAL)
        )
        embedded_source_key = canonical_by_pair[
            (ResourceKind.CONDENSED_PAIRS, Space.EMBEDDED)
        ]
    for source_key in (original_source_key, embedded_source_key):
        if source_key is not None:
            consumer_sets[source_key].update(all_pair_consumers)
    if order_key is not None:
        consumer_sets[order_key].update(ordered_pair_consumers)

    topographic_consumers = (
        set()
        if topographic_statistics_key is None
        else consumer_sets[topographic_statistics_key]
    )
    topographic_original_knn_key = None
    topographic_embedded_knn_key = None
    if topographic_statistics_key is not None:
        topographic_original_knn_key = canonical_by_pair[
            (ResourceKind.STABLE_KNN, Space.ORIGINAL)
        ]
        topographic_embedded_knn_key = canonical_by_pair[
            (ResourceKind.STABLE_KNN, Space.EMBEDDED)
        ]
        consumer_sets[topographic_original_knn_key].update(topographic_consumers)
        consumer_sets[topographic_embedded_knn_key].update(topographic_consumers)

    for profile_key in parameterized_keys.values():
        profile_consumers = consumer_sets[profile_key]
        distance_key = canonical_by_pair.get(
            (ResourceKind.DISTANCE_MATRIX, profile_key.space)
        )
        if distance_key is not None:
            consumer_sets[distance_key].update(profile_consumers)

    rank_comparison_consumers = (
        set()
        if rank_comparison_statistics_key is None
        else consumer_sets[rank_comparison_statistics_key]
    )
    rank_original_knn_key = None
    if rank_comparison_statistics_key is not None:
        rank_original_knn_key = canonical_by_pair[
            (ResourceKind.STABLE_KNN, Space.ORIGINAL)
        ]
        consumer_sets[rank_original_knn_key].update(rank_comparison_consumers)

    neighbor_statistics_consumers = (
        set()
        if neighbor_statistics_key is None
        else consumer_sets[neighbor_statistics_key]
    )
    neighbor_original_key = None
    neighbor_embedded_key = None
    if neighbor_statistics_key is not None:
        neighbor_original_key = canonical_by_pair[(ResourceKind.KNN, Space.ORIGINAL)]
        neighbor_embedded_key = canonical_by_pair[(ResourceKind.KNN, Space.EMBEDDED)]
        consumer_sets[neighbor_original_key].update(neighbor_statistics_consumers)
        consumer_sets[neighbor_embedded_key].update(neighbor_statistics_consumers)

    if pair_strategy is PairStrategy.DENSE:
        for metric_index, metric_plan in enumerate(metric_plans):
            for binding in metric_plan.bindings:
                for request in binding.requests:
                    if request.kind not in {
                        ResourceKind.KNN,
                        ResourceKind.NEIGHBOR_RANKING,
                    }:
                        continue
                    distance_key = canonical_by_pair[
                        (ResourceKind.DISTANCE_MATRIX, request.space)
                    ]
                    consumer_sets[distance_key].add(metric_index)
    consumers = {key: tuple(sorted(indices)) for key, indices in consumer_sets.items()}

    rank_requested_ks = tuple(
        sorted(
            {
                request.k
                for request in all_requests
                if request.kind is ResourceKind.RANK_COMPARISONS
                and request.k is not None
            }
        )
    )
    release_after_prepare: dict[Space, tuple[ResourceKey, ...]] = {}
    if (
        pair_strategy is PairStrategy.CONDENSED
        and not has_pair_statistics
        and original_source_key is not None
    ):
        # The sorted ranks survive across embeddings. The original lengths
        # are needed only to create them and are budgeted during preparation.
        release_after_prepare[Space.ORIGINAL] = (original_source_key,)
    estimated_cache_bytes = _estimate_cache_bytes(
        resources,
        n_samples,
        rank_membership_ks=rank_membership_ks,
        lcmc_ks=lcmc_ks,
        nd_requests=nd_requests,
    )
    original_cache_bytes = _estimate_cache_bytes(
        [key for key in resources if key.space is Space.ORIGINAL],
        n_samples,
        rank_membership_ks=rank_membership_ks,
        lcmc_ks=lcmc_ks,
        nd_requests=nd_requests,
    )
    pair_plan = None
    peak_working_bytes = 0
    available_work_bytes = (
        DEFAULT_RESOURCE_WORK_BYTES
        if memory_budget is None
        else max(0, memory_budget - estimated_cache_bytes)
    )
    if pair_strategy is not None:
        pair_work_bytes = (
            DEFAULT_PAIR_WORK_BYTES if memory_budget is None else available_work_bytes
        )
        block_rows = None
        chunk_pairs = None
        statistics_working_bytes = 0
        if statistics_key is not None:
            if pair_strategy is PairStrategy.CONDENSED:
                chunk_pairs = max(
                    1,
                    min(
                        pair_count,
                        pair_work_bytes // CONDENSED_WORK_BYTES_PER_PAIR,
                    ),
                )
                statistics_working_bytes = chunk_pairs * CONDENSED_WORK_BYTES_PER_PAIR
            else:
                block_rows = max(
                    1,
                    min(
                        n_samples,
                        math.isqrt(pair_work_bytes // PAIR_WORK_BYTES_PER_CELL),
                    ),
                )
                statistics_working_bytes = PAIR_WORK_BYTES_PER_CELL * block_rows**2
        planned_temporary_bytes = 0
        if (
            ordered_statistics_key is not None
            and pair_strategy is PairStrategy.EXTERNAL
        ):
            chunk_pairs = max(
                1,
                min(
                    pair_count,
                    pair_work_bytes // EXTERNAL_ORDER_WORK_BYTES_PER_PAIR,
                ),
            )
            ordered_working_bytes = chunk_pairs * EXTERNAL_ORDER_WORK_BYTES_PER_PAIR
            record_bytes = pair_count * (
                2 * np.dtype(np.float64).itemsize
                + compact_index_dtype(pair_count).itemsize
            )
            rank_bytes = (
                pair_count * np.dtype(np.float64).itemsize
                if "spearman_rho"
                in tuple(
                    metric_plans[index].metric_id
                    for index in sorted(ordered_pair_consumers)
                )
                else 0
            )
            pava_bytes = (
                pair_count
                * (np.dtype(np.int64).itemsize + 2 * np.dtype(np.float64).itemsize)
                if "non_metric_stress"
                in tuple(
                    metric_plans[index].metric_id
                    for index in sorted(ordered_pair_consumers)
                )
                else 0
            )
            planned_temporary_bytes = max(
                2 * record_bytes,
                record_bytes + rank_bytes + pava_bytes,
                2 * record_bytes + rank_bytes,
            )
            if temporary_budget is None or planned_temporary_bytes > temporary_budget:
                raise MemoryError(
                    "Estimated exact external pair ordering exceeds "
                    "temporary_budget "
                    f"({planned_temporary_bytes} > {temporary_budget})"
                )
        else:
            ordered_working_bytes = (
                pair_count * ORDERED_WORK_BYTES_PER_PAIR
                if ordered_statistics_key is not None
                else 0
            )
        working_bytes = max(statistics_working_bytes, ordered_working_bytes)
        peak_working_bytes = max(peak_working_bytes, working_bytes)
        pair_plan = PairExecutionPlan(
            strategy=pair_strategy,
            statistics_key=statistics_key,
            ordered_statistics_key=ordered_statistics_key,
            order_key=order_key,
            original_source_key=original_source_key,
            embedded_source_key=embedded_source_key,
            pair_count=pair_count,
            block_rows=block_rows,
            chunk_pairs=chunk_pairs,
            working_bytes=working_bytes,
            metric_ids=tuple(
                metric_plans[index].metric_id for index in sorted(pair_consumers)
            ),
            ordered_metric_ids=tuple(
                metric_plans[index].metric_id
                for index in sorted(ordered_pair_consumers)
            ),
            temporary_directory=temporary_directory,
            temporary_budget_bytes=temporary_budget,
            planned_temporary_bytes=planned_temporary_bytes,
            stress_ties=tuple(
                dict.fromkeys(
                    metrics[i].params["ties"]
                    for i in sorted(ordered_pair_consumers)
                    if metric_plans[i].metric_id == "non_metric_stress"
                )
            ),
        )

    resource_working_bytes = {}
    if backend == "numpy" and pair_strategy is PairStrategy.CONDENSED:
        # Distance construction finishes before pair reductions. Lend it
        # their scratch budget without increasing the planned peak.
        for key in resources:
            if key.kind is ResourceKind.CONDENSED_PAIRS:
                resource_working_bytes[key] = pair_plan.working_bytes
    if expected_key is not None:
        bytes_per_row = n_samples * EXPECTED_CELL_BYTES
        rows = max(1, min(n_samples, available_work_bytes // bytes_per_row))
        resource_working_bytes[expected_key] = rows * bytes_per_row
        peak_working_bytes = max(peak_working_bytes, rows * bytes_per_row)
    for key in resources:
        if key.kind not in PROFILE_KINDS:
            continue
        distance_key = canonical_by_pair.get((ResourceKind.DISTANCE_MATRIX, key.space))
        if key.kind is ResourceKind.CONDITIONAL:
            # One fit per input perplexity. Squared distances plus row scratch.
            # A standalone geodesic fit must first produce the input matrix.
            matrices = 2 if geodesic and distance_key is None else 1
            working_bytes = matrices * 8 * n_samples**2 + 128 * n_samples
        elif key.kind is ResourceKind.KL_OUTPUT:
            # Allow for upper-triangle indices, masses, log distances and the
            # temporary arrays used to evaluate a Student scale candidate.
            # SNE alone processes output rows individually.
            joint = any(
                metrics[i].params["method"] == "tsne" for i in consumer_sets[key]
            )
            working_bytes = 80 * n_samples**2 if joint else 160 * n_samples
        elif distance_key is not None and key.kind is ResourceKind.DENSITY:
            working_bytes = n_samples * n_samples * np.dtype(np.float64).itemsize
        else:
            bytes_per_row = n_samples * DENSITY_WORK_BYTES_PER_CELL
            block_rows = max(
                1,
                min(n_samples, available_work_bytes // bytes_per_row),
            )
            working_bytes = block_rows * bytes_per_row
        resource_working_bytes[key] = working_bytes
        peak_working_bytes = max(peak_working_bytes, working_bytes)
    if backend in {"mlx", "torch"}:
        for key in resources:
            if key.kind in {
                ResourceKind.DISTANCE_MATRIX,
                ResourceKind.CONDENSED_PAIRS,
            }:
                bytes_per_row = (
                    n_samples * resource_dtype_bytes * MLX_PAIRWISE_WORK_ARRAYS
                )
            elif (
                geodesic
                and key.space is Space.ORIGINAL
                and key.kind in {ResourceKind.KNN, ResourceKind.STABLE_KNN}
            ):
                bytes_per_row = n_samples * RANK_CELL_BYTES
            elif backend == "mlx" and key.kind in {
                ResourceKind.KNN,
                ResourceKind.STABLE_KNN,
            }:
                bytes_per_row = n_samples * (
                    resource_dtype_bytes * MLX_NEIGHBOR_FLOAT_WORK_ARRAYS
                    + compact_index_dtype(n_samples).itemsize
                    * MLX_KNN_INDEX_WORK_ARRAYS
                )
            elif backend == "mlx" and key.kind is ResourceKind.NEIGHBOR_RANKING:
                bytes_per_row = n_samples * (
                    resource_dtype_bytes * MLX_NEIGHBOR_FLOAT_WORK_ARRAYS
                    + compact_index_dtype(n_samples).itemsize
                    * MLX_RANKING_INDEX_WORK_ARRAYS
                )
            elif backend == "torch" and key.kind in {
                ResourceKind.KNN,
                ResourceKind.STABLE_KNN,
            }:
                bytes_per_row = n_samples * (
                    resource_dtype_bytes * MLX_NEIGHBOR_FLOAT_WORK_ARRAYS
                    + np.dtype(np.int64).itemsize * TORCH_KNN_INDEX_WORK_ARRAYS
                )
            elif backend == "torch" and key.kind is ResourceKind.NEIGHBOR_RANKING:
                bytes_per_row = n_samples * (
                    resource_dtype_bytes * MLX_NEIGHBOR_FLOAT_WORK_ARRAYS
                    + np.dtype(np.int64).itemsize * TORCH_RANKING_INDEX_WORK_ARRAYS
                )
            else:
                continue
            block_rows = max(
                1,
                min(n_samples, available_work_bytes // bytes_per_row),
            )
            working_bytes = block_rows * bytes_per_row
            resource_working_bytes[key] = working_bytes
            peak_working_bytes = max(peak_working_bytes, working_bytes)
    if provider_working_memory is not None:
        for key in resources:
            if key in resource_working_bytes:
                continue
            working_bytes = provider_working_memory(
                key,
                n_samples,
                available_work_bytes,
            )
            if working_bytes is None:
                continue
            if isinstance(working_bytes, bool) or not isinstance(
                working_bytes, (int, np.integer)
            ):
                raise TypeError(
                    "Backend working_memory_bytes() must return an integer or None"
                )
            working_bytes = int(working_bytes)
            if working_bytes < 1:
                raise ValueError(
                    "Backend working_memory_bytes() must return a positive value"
                )
            resource_working_bytes[key] = working_bytes
            peak_working_bytes = max(peak_working_bytes, working_bytes)
    for key in resources:
        if (
            key.kind not in {ResourceKind.KNN, ResourceKind.STABLE_KNN}
            or key in resource_working_bytes
        ):
            continue
        bytes_per_row = n_samples * (
            RANK_CELL_BYTES
            if backend == "numpy" or geodesic
            else KNN_WORK_BYTES_PER_CELL
        )
        block_rows = max(
            1,
            min(n_samples, available_work_bytes // bytes_per_row),
        )
        working_bytes = block_rows * bytes_per_row
        resource_working_bytes[key] = working_bytes
        peak_working_bytes = max(peak_working_bytes, working_bytes)

    topographic_plan = None
    if topographic_statistics_key is not None:
        assert topographic_original_knn_key is not None
        assert topographic_embedded_knn_key is not None
        bytes_per_row = (
            topographic_k
            * (original_dimension + 5)
            * TOPOGRAPHIC_WORK_BYTES_PER_SELECTED_DISTANCE
        )
        block_rows = max(
            1,
            min(n_samples, available_work_bytes // bytes_per_row),
        )
        working_bytes = block_rows * bytes_per_row
        peak_working_bytes = max(peak_working_bytes, working_bytes)
        topographic_plan = TopographicExecutionPlan(
            statistics_key=topographic_statistics_key,
            original_knn_key=topographic_original_knn_key,
            embedded_knn_key=topographic_embedded_knn_key,
            k=topographic_k,
            block_rows=block_rows,
            work_budget_bytes=available_work_bytes,
            working_bytes=working_bytes,
            metric_ids=tuple(
                metric_plans[index].metric_id for index in sorted(topographic_consumers)
            ),
            requested_ks=tuple(
                sorted(
                    {
                        request.k
                        for request in all_requests
                        if request.kind is ResourceKind.TOPOGRAPHIC_PRODUCT_STATISTICS
                        and request.k is not None
                    }
                )
            ),
            geodesic=geodesic,
        )

    rank_comparison_plan = None
    if rank_comparison_statistics_key is not None:
        assert rank_original_knn_key is not None
        largest_membership_k = max(rank_membership_ks, default=0)
        sort_bytes_per_row = n_samples * (
            RANK_CELL_BYTES
            if backend == "numpy" or geodesic
            else SELECTED_RANK_WORK_BYTES_PER_CELL
        )
        membership_bytes_per_row = (
            largest_membership_k**2 * RANK_WORK_BYTES_PER_COMPARISON
        )
        bytes_per_row = (
            max(1, sort_bytes_per_row + membership_bytes_per_row)
            if backend in {"mlx", "torch"} and not geodesic
            else max(1, sort_bytes_per_row, membership_bytes_per_row)
        )
        fixed_working_bytes = (
            16 * n_samples * rank_comparison_k
            if backend == "torch" and not geodesic
            else 0
        )
        block_work_budget = max(0, available_work_bytes - fixed_working_bytes)
        block_rows = max(
            1,
            min(n_samples, block_work_budget // bytes_per_row),
        )
        working_bytes = fixed_working_bytes + block_rows * bytes_per_row
        peak_working_bytes = max(peak_working_bytes, working_bytes)
        rank_comparison_plan = RankComparisonExecutionPlan(
            statistics_key=rank_comparison_statistics_key,
            original_knn_key=rank_original_knn_key,
            k=rank_comparison_k,
            membership_ks=rank_membership_ks,
            requested_ks=rank_requested_ks,
            block_rows=block_rows,
            work_budget_bytes=available_work_bytes,
            working_bytes=working_bytes,
            metric_ids=tuple(
                metric_plans[index].metric_id
                for index in sorted(rank_comparison_consumers)
            ),
            geodesic=geodesic,
            fixed_working_bytes=fixed_working_bytes,
        )

    neighbor_statistics_plan = None
    if neighbor_statistics_key is not None:
        assert neighbor_original_key is not None
        assert neighbor_embedded_key is not None
        largest_lcmc_k = max(lcmc_ks, default=0)
        lcmc_bytes_per_row = max(
            1,
            largest_lcmc_k**2 * NEIGHBOR_WORK_BYTES_PER_COMPARISON,
        )
        lcmc_block_rows = max(
            1,
            min(n_samples, available_work_bytes // lcmc_bytes_per_row),
        )
        lcmc_working_bytes = lcmc_block_rows * lcmc_bytes_per_row
        # Full neighborhoods have identical counts in both spaces.
        nd_width = max((k for k, _ in nd_requests if k < n_samples - 1), default=0)
        graph_bytes = 4 * n_samples * nd_width * NEIGHBOR_GRAPH_BYTES_PER_EDGE
        product_bytes_per_row = n_samples * NEIGHBOR_PRODUCT_BYTES_PER_CELL
        product_budget = max(0, available_work_bytes - graph_bytes)
        product_block_rows = max(
            1,
            min(n_samples, product_budget // product_bytes_per_row),
        )
        nd_working_bytes = (
            graph_bytes + product_block_rows * product_bytes_per_row if nd_width else 0
        )
        working_bytes = max(lcmc_working_bytes, nd_working_bytes)
        peak_working_bytes = max(peak_working_bytes, working_bytes)
        neighbor_statistics_plan = NeighborStatisticsExecutionPlan(
            statistics_key=neighbor_statistics_key,
            original_knn_key=neighbor_original_key,
            embedded_knn_key=neighbor_embedded_key,
            k=neighbor_statistics_k,
            lcmc_ks=lcmc_ks,
            nd_requests=nd_requests,
            block_rows=product_block_rows,
            work_budget_bytes=available_work_bytes,
            working_bytes=working_bytes,
            metric_ids=tuple(
                metric_plans[index].metric_id
                for index in sorted(neighbor_statistics_consumers)
            ),
        )

    snc_plan = None
    snc_metric_indices = [
        index
        for index, metric in enumerate(metrics)
        if metric.definition.id == "steadiness_cohesiveness"
    ]
    if snc_metric_indices:
        requested_workers = {}
        effective_workers = {}
        metric_graph_bytes = {}
        metric_iteration_bytes = {}
        metric_working_bytes = {}
        for metric_index in snc_metric_indices:
            params = metrics[metric_index].params
            k = params["k"]
            walk_num = max(1, int(n_samples * params["walk_num_ratio"]))
            workers = params["n_jobs"]
            usable_workers = min(workers, params["iteration"])
            graph_entries = n_samples * n_samples
            graph_bytes = (
                graph_entries * GRAPH_BYTES_PER_CELL
                + 2 * n_samples * k * np.dtype(np.float64).itemsize
            )
            cluster_size = min(n_samples, walk_num + k + 1)
            iteration_bytes = max(
                1,
                ITERATION_BYTES_PER_CELL * cluster_size * cluster_size,
            )
            if memory_budget is None:
                planned_workers = usable_workers
            else:
                worker_capacity = max(
                    0,
                    (available_work_bytes - graph_bytes) // iteration_bytes,
                )
                planned_workers = max(1, min(usable_workers, worker_capacity))
            working_bytes = graph_bytes + planned_workers * iteration_bytes
            requested_workers[metric_index] = workers
            effective_workers[metric_index] = planned_workers
            metric_graph_bytes[metric_index] = graph_bytes
            metric_iteration_bytes[metric_index] = iteration_bytes
            metric_working_bytes[metric_index] = working_bytes
            peak_working_bytes = max(peak_working_bytes, working_bytes)
        snc_plan = SNCExecutionPlan(
            requested_workers=requested_workers,
            effective_workers=effective_workers,
            graph_bytes=metric_graph_bytes,
            iteration_bytes=metric_iteration_bytes,
            metric_working_bytes=metric_working_bytes,
            working_bytes=max(metric_working_bytes.values()),
        )

    planned_peak_bytes = estimated_cache_bytes + peak_working_bytes
    per_embedding_peak_bytes = planned_peak_bytes - original_cache_bytes

    return ExecutionPlan(
        resources=tuple(resources),
        metric_plans=tuple(metric_plans),
        request_to_key=request_to_key,
        consumers=consumers,
        estimated_cache_bytes=estimated_cache_bytes,
        original_cache_bytes=original_cache_bytes,
        per_embedding_peak_bytes=per_embedding_peak_bytes,
        planned_peak_bytes=planned_peak_bytes,
        memory_budget_bytes=memory_budget,
        pair_plan=pair_plan,
        topographic_plan=topographic_plan,
        rank_comparison_plan=rank_comparison_plan,
        neighbor_statistics_plan=neighbor_statistics_plan,
        snc_plan=snc_plan,
        resource_working_bytes=resource_working_bytes,
        release_after_prepare=release_after_prepare,
    )


def _estimate_non_pair_cache_bytes(
    requests: list[ResourceRequest],
    maxima: dict[tuple[ResourceKind, Space], int],
    *,
    expected_key: ResourceKey | None,
    n_samples: int,
    rank_membership_ks: tuple[int, ...],
    lcmc_ks: tuple[int, ...],
    nd_requests: tuple[tuple[int, str], ...],
) -> int:
    """Estimate resources that coexist with either exact pair strategy."""

    requested_pairs = {(request.kind, request.space) for request in requests}
    resources: list[ResourceKey] = []
    if expected_key is not None:
        resources.append(expected_key)
    for space in (Space.ORIGINAL, Space.EMBEDDED):
        if (ResourceKind.DISTANCE_MATRIX, space) in requested_pairs:
            resources.append(ResourceKey(ResourceKind.DISTANCE_MATRIX, space))

        resources.extend(
            {
                ResourceKey(r.kind, space, parameter=r.parameter)
                for r in requests
                if r.kind in PROFILE_KINDS and r.space is space
            }
        )

        ranking_k = maxima.get((ResourceKind.NEIGHBOR_RANKING, space), -1)
        knn_k = maxima.get((ResourceKind.KNN, space), -1)
        if ranking_k >= 0:
            resources.append(
                ResourceKey(
                    ResourceKind.NEIGHBOR_RANKING,
                    space,
                    max(ranking_k, knn_k),
                )
            )
        elif knn_k >= 0:
            resources.append(ResourceKey(ResourceKind.KNN, space, knn_k))

        stable_knn_k = maxima.get((ResourceKind.STABLE_KNN, space), -1)
        if stable_knn_k >= 0:
            resources.append(ResourceKey(ResourceKind.STABLE_KNN, space, stable_knn_k))

    topographic_k = maxima.get(
        (ResourceKind.TOPOGRAPHIC_PRODUCT_STATISTICS, Space.PAIRED),
        -1,
    )
    if topographic_k >= 0:
        resources.append(
            ResourceKey(
                ResourceKind.TOPOGRAPHIC_PRODUCT_STATISTICS,
                Space.PAIRED,
                topographic_k,
            )
        )

    rank_comparison_k = maxima.get(
        (ResourceKind.RANK_COMPARISONS, Space.PAIRED),
        -1,
    )
    if rank_comparison_k >= 0:
        resources.append(
            ResourceKey(
                ResourceKind.RANK_COMPARISONS,
                Space.PAIRED,
                rank_comparison_k,
            )
        )

    neighbor_statistics_k = maxima.get(
        (ResourceKind.NEIGHBOR_STATISTICS, Space.PAIRED),
        -1,
    )
    if neighbor_statistics_k >= 0:
        resources.append(
            ResourceKey(
                ResourceKind.NEIGHBOR_STATISTICS,
                Space.PAIRED,
                neighbor_statistics_k,
            )
        )

    return _estimate_cache_bytes(
        resources,
        n_samples,
        rank_membership_ks=rank_membership_ks,
        lcmc_ks=lcmc_ks,
        nd_requests=nd_requests,
    )


def _estimate_cache_bytes(
    resources: list[ResourceKey],
    n_samples: int,
    *,
    rank_membership_ks: tuple[int, ...] = (),
    lcmc_ks: tuple[int, ...] = (),
    nd_requests: tuple[tuple[int, str], ...] = (),
    excluded_keys: set[ResourceKey] | None = None,
) -> int:
    index_bytes = compact_index_dtype(n_samples).itemsize
    total = 0
    for key in resources:
        if excluded_keys is not None and key in excluded_keys:
            continue
        if key.kind is ResourceKind.DISTANCE_MATRIX:
            total += n_samples * n_samples * np.dtype(np.float64).itemsize
        elif key.kind in {ResourceKind.KL_OUTPUT, ResourceKind.CONDITIONAL}:
            total += n_samples**2 * np.dtype(np.float64).itemsize
        elif key.kind in PROFILE_KINDS:
            total += n_samples * np.dtype(np.float64).itemsize
        elif key.kind is ResourceKind.CONDENSED_PAIRS:
            total += n_samples * (n_samples - 1) // 2 * np.dtype(np.float64).itemsize
        elif key.kind is ResourceKind.PAIR_ORDER:
            pair_count = n_samples * (n_samples - 1) // 2
            pair_index_bytes = compact_index_dtype(pair_count).itemsize
            total += pair_count * (pair_index_bytes + np.dtype(np.float64).itemsize)
        elif key.kind is ResourceKind.NEIGHBOR_RANKING:
            assert key.k is not None
            total += n_samples * n_samples * index_bytes
            total += n_samples * key.k * index_bytes
        elif key.kind in {ResourceKind.KNN, ResourceKind.STABLE_KNN}:
            assert key.k is not None
            total += n_samples * key.k * index_bytes
        elif key.kind is ResourceKind.TOPOGRAPHIC_PRODUCT_STATISTICS:
            assert key.k is not None
            total += key.k * np.dtype(np.float64).itemsize
        elif key.kind is ResourceKind.EXPECTED_TNC:
            total += (
                2
                * n_samples
                * (len(key.ks) + len(key.ca_ks))
                * np.dtype(np.float64).itemsize
            )
        elif key.kind is ResourceKind.RANK_COMPARISONS:
            assert key.k is not None
            total += 3 * n_samples * key.k * index_bytes
            total += 2 * n_samples * sum(rank_membership_ks)
        elif key.kind is ResourceKind.NEIGHBOR_STATISTICS:
            total += (n_samples + 1) * len(lcmc_ks) * np.dtype(np.float64).itemsize
            total += len(nd_requests) * np.dtype(np.float64).itemsize
    return int(total)
