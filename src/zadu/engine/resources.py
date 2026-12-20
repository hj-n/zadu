"""Typed resource contracts and the exact resource cache."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from zadu.backends.base import ExactResourceProvider
    from zadu.engine.planner import ExecutionPlan, MetricPlan


class Space(str, Enum):
    ORIGINAL = "orig"
    EMBEDDED = "emb"
    PAIRED = "pair"


class ResourceKind(str, Enum):
    DISTANCE_MATRIX = "distance_matrix"
    DENSITY = "density"
    CHAZAL = "chazal_profile"
    CONDITIONAL = "conditional_probabilities"
    KL_OUTPUT = "kl_output"
    CONDENSED_PAIRS = "condensed_pairs"
    PAIR_ORDER = "pair_order"
    KNN = "knn"
    STABLE_KNN = "stable_knn"
    NEIGHBOR_RANKING = "neighbor_ranking"
    PAIR_STATISTICS = "pair_statistics"
    ORDERED_PAIR_STATISTICS = "ordered_pair_statistics"
    TOPOGRAPHIC_PRODUCT_STATISTICS = "topographic_product_statistics"
    EXPECTED_TNC = "expected_tnc"
    RANK_COMPARISONS = "rank_comparisons"
    NEIGHBOR_STATISTICS = "neighbor_statistics"


class PairStrategy(str, Enum):
    DENSE = "dense"
    CONDENSED = "condensed"
    STREAMING = "streaming"
    EXTERNAL = "external"


def compact_index_dtype(n_samples: int) -> np.dtype:
    """Return the smallest signed dtype that safely represents sample indices."""

    if n_samples < 0:
        raise ValueError("n_samples must be zero or greater")
    if n_samples <= np.iinfo(np.int32).max + 1:
        return np.dtype(np.int32)
    return np.dtype(np.int64)


@dataclass(frozen=True, slots=True)
class ResourceRequirement:
    """One metric argument backed by one resource from each listed space."""

    argument: str
    kind: ResourceKind
    spaces: tuple[Space, ...]
    uses_k: bool = False
    parameter_name: str | None = None
    class_aware: bool = False


DISTANCE_MATRICES = ResourceRequirement(
    "distance_matrices",
    ResourceKind.DISTANCE_MATRIX,
    (Space.ORIGINAL, Space.EMBEDDED),
)
DENSITIES = ResourceRequirement(
    "densities",
    ResourceKind.DENSITY,
    (Space.ORIGINAL, Space.EMBEDDED),
    parameter_name="sigma",
)
CONDITIONAL_PROBABILITIES = ResourceRequirement(
    "conditional_probabilities",
    ResourceKind.CONDITIONAL,
    (Space.ORIGINAL,),
    parameter_name="perplexity",
)
KL_OUTPUT = ResourceRequirement("kl_output", ResourceKind.KL_OUTPUT, (Space.EMBEDDED,))
CHAZAL_PROFILES = ResourceRequirement(
    "chazal_profiles",
    ResourceKind.CHAZAL,
    (Space.ORIGINAL, Space.EMBEDDED),
    parameter_name="mass",
)
KNN_ORIG_INFO = ResourceRequirement(
    "knn_info", ResourceKind.KNN, (Space.ORIGINAL,), uses_k=True
)
KNN_INFO = ResourceRequirement(
    "knn_info",
    ResourceKind.KNN,
    (Space.ORIGINAL, Space.EMBEDDED),
    uses_k=True,
)
KNN_RANKING_INFO = ResourceRequirement(
    "knn_ranking_info",
    ResourceKind.NEIGHBOR_RANKING,
    (Space.ORIGINAL, Space.EMBEDDED),
    uses_k=True,
)
KNN_EMB_INFO = ResourceRequirement(
    "knn_emb_info",
    ResourceKind.KNN,
    (Space.EMBEDDED,),
    uses_k=True,
)
SNC_KNN_INFO = ResourceRequirement(
    "knn_info",
    ResourceKind.KNN,
    (Space.ORIGINAL, Space.EMBEDDED),
    uses_k=True,
)
TOPOGRAPHIC_KNN_INFO = ResourceRequirement(
    "knn_info",
    ResourceKind.STABLE_KNN,
    (Space.ORIGINAL, Space.EMBEDDED),
    uses_k=True,
)
PAIR_STATISTICS = ResourceRequirement(
    "pair_statistics",
    ResourceKind.PAIR_STATISTICS,
    (Space.PAIRED,),
)
ORDERED_PAIR_STATISTICS = ResourceRequirement(
    "ordered_pair_statistics",
    ResourceKind.ORDERED_PAIR_STATISTICS,
    (Space.PAIRED,),
)
TOPOGRAPHIC_PRODUCT_STATISTICS = ResourceRequirement(
    "topographic_product_statistics",
    ResourceKind.TOPOGRAPHIC_PRODUCT_STATISTICS,
    (Space.PAIRED,),
    uses_k=True,
)
EXPECTED_TNC = ResourceRequirement(
    "tnc_penalties", ResourceKind.EXPECTED_TNC, (Space.PAIRED,), uses_k=True
)
EXPECTED_CA_TNC = ResourceRequirement(
    "tnc_penalties",
    ResourceKind.EXPECTED_TNC,
    (Space.PAIRED,),
    uses_k=True,
    class_aware=True,
)
RANK_COMPARISONS = ResourceRequirement(
    "rank_comparisons",
    ResourceKind.RANK_COMPARISONS,
    (Space.PAIRED,),
    uses_k=True,
)
NEIGHBOR_STATISTICS = ResourceRequirement(
    "neighbor_statistics",
    ResourceKind.NEIGHBOR_STATISTICS,
    (Space.PAIRED,),
    uses_k=True,
)


@dataclass(frozen=True, slots=True)
class ResourceRequest:
    kind: ResourceKind
    space: Space
    k: int | None = None
    parameter: float | None = None
    class_aware: bool = False


@dataclass(frozen=True, slots=True)
class ResourceKey:
    """Canonical resource allocated by an execution plan."""

    kind: ResourceKind
    space: Space
    k: int | None = None
    parameter: float | None = None
    ks: tuple[int, ...] = ()
    ca_ks: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class NeighborRanking:
    indices: npt.NDArray
    ranking: npt.NDArray


@dataclass(frozen=True, slots=True)
class KLGeometry:
    """Output distances or their squares after scaling by 2**(-exponent)."""

    distances: npt.NDArray
    exponent: int
    squared: bool = False


@dataclass(frozen=True, slots=True)
class ChazalProfile:
    """Pointwise distances in units of 2**exponent."""

    distances: np.ndarray
    diameter: float
    exponent: int
    mass: float

    def normalized(self):
        return self.distances / self.diameter

    def details(self):
        # Scores are defined even when the diameter exceeds float64.
        with np.errstate(over="ignore", under="ignore"):
            raw = np.ldexp(self.distances, self.exponent)
            diameter = np.ldexp(self.diameter, self.exponent)
        result = dict(
            distances=[float(v) if np.isfinite(v) else None for v in raw],
            diameter=float(diameter) if np.isfinite(diameter) else None,
            normalized=self.normalized().tolist(),
        )
        if not np.isfinite(diameter) or np.any((raw == 0) & (self.distances > 0)):
            result.update(
                scaled_distances=self.distances.tolist(),
                scaled_diameter=self.diameter,
                exponent=self.exponent,
            )
        return result


@dataclass(frozen=True, slots=True)
class PairStatistics:
    """Statistics over unique pairs.

    Pearson means and centered moments use units of each running maximum.
    For Stress, multiply the ratio of square roots by 2**stress_shift
    to restore the physical units of the two norms.
    """

    count: int
    mean_orig: float
    mean_emb: float
    m2_orig: float
    m2_emb: float
    co_moment: float
    sum_orig_squared: float
    sum_emb_squared: float
    sum_product: float
    sum_squared_difference: float
    min_orig: float
    max_orig: float
    min_emb: float
    max_emb: float
    strategy: PairStrategy
    block_count: int
    block_rows: int | None
    chunk_pairs: int | None
    scale_residual_squared: float | None = None
    refined_pearson: float | None = None
    stress_shift: int = 0
    fitted_stress: float | None = None


@dataclass(frozen=True, slots=True)
class PairOrder:
    """Reusable original-space ordering and tie-aware ranks for exact pairs."""

    indices: npt.NDArray
    sorted_ranks: npt.NDArray
    min_distance: float
    max_distance: float


@dataclass(frozen=True, slots=True)
class OrderedPairStatistics:
    """Final exact results from metrics that require all pair distances ordered."""

    spearman_rho: float | None
    non_metric_stress: float | None
    strategy: PairStrategy
    pair_count: int
    primary_stress: float | None = None


@dataclass(frozen=True, slots=True)
class TopographicProductStatistics:
    """Scores at the requested cutoffs, indexed by k - 1."""

    scores: npt.NDArray
    block_count: int
    block_rows: int
    n: int | None = None


@dataclass(frozen=True, slots=True)
class RankComparisons:
    """Cross-space ranks and exact per-k neighborhood membership masks."""

    orig_ranks_of_emb: npt.NDArray
    emb_ranks_of_orig: npt.NDArray
    orig_indices: npt.NDArray
    emb_indices: npt.NDArray
    emb_in_orig: dict[int, npt.NDArray]
    orig_in_emb: dict[int, npt.NDArray]


@dataclass(frozen=True, slots=True)
class NeighborStatistics:
    """Exact neighbor-derived results shared by LCMC and ND metrics."""

    local_lcmc: dict[int, npt.NDArray]
    neighbor_dissimilarity: dict[tuple[int, str] | int, float]
    global_lcmc: dict[int, float] = field(default_factory=dict)


@dataclass(slots=True)
class ResourceRecord:
    key: ResourceKey
    provider: str
    dtype: str | dict[str, str] | None
    build_seconds: float
    bytes: int
    generation: int
    details: dict[str, Any]
    released: bool = False


def resource_nbytes(value: Any) -> int:
    if isinstance(value, (ChazalProfile, KLGeometry)):
        return int(value.distances.nbytes)
    if isinstance(value, NeighborRanking):
        return int(value.indices.nbytes + value.ranking.nbytes)
    if isinstance(value, PairOrder):
        return int(value.indices.nbytes + value.sorted_ranks.nbytes)
    if isinstance(value, TopographicProductStatistics):
        return int(value.scores.nbytes)
    if isinstance(value, RankComparisons):
        arrays = (
            value.orig_ranks_of_emb,
            value.emb_ranks_of_orig,
            value.emb_indices,
            *value.emb_in_orig.values(),
            *value.orig_in_emb.values(),
        )
        return int(sum(array.nbytes for array in arrays))
    if isinstance(value, NeighborStatistics):
        return int(
            sum(array.nbytes for array in value.local_lcmc.values())
            + (len(value.global_lcmc) + len(value.neighbor_dissimilarity))
            * np.dtype(np.float64).itemsize
        )
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    return 0


def resource_dtype(value: Any) -> str | dict[str, str] | None:
    if isinstance(value, NeighborRanking):
        return {
            "indices": value.indices.dtype.name,
            "ranking": value.ranking.dtype.name,
        }
    if isinstance(value, PairOrder):
        return {
            "indices": value.indices.dtype.name,
            "sorted_ranks": value.sorted_ranks.dtype.name,
        }
    if isinstance(value, np.ndarray):
        return value.dtype.name
    if isinstance(
        value, (PairStatistics, OrderedPairStatistics, ChazalProfile, KLGeometry)
    ):
        return "float64"
    if isinstance(value, TopographicProductStatistics):
        return value.scores.dtype.name
    if isinstance(value, RankComparisons):
        return {
            "indices": value.orig_indices.dtype.name,
            "ranks": value.orig_ranks_of_emb.dtype.name,
            "membership": "bool",
        }
    if isinstance(value, NeighborStatistics):
        return "float64"
    return None


_NEIGHBOR_TABLES = frozenset(
    (ResourceKind.KNN, ResourceKind.STABLE_KNN, ResourceKind.NEIGHBOR_RANKING)
)


def _freeze_resource(value: Any) -> None:
    """Recursively mark arrays in one package-owned resource as read-only."""

    if isinstance(value, np.ndarray):
        value.flags.writeable = False
    elif isinstance(value, (KLGeometry, ChazalProfile)):
        _freeze_resource(value.distances)
    elif isinstance(value, NeighborRanking):
        _freeze_resource(value.indices)
        _freeze_resource(value.ranking)
    elif isinstance(value, PairOrder):
        _freeze_resource(value.indices)
        _freeze_resource(value.sorted_ranks)
    elif isinstance(value, dict):
        for item in value.values():
            _freeze_resource(item)


class _PlannedPrefix(np.ndarray):
    """Internal, read-only view sliced from the current plan's ordered table."""


class OriginalLabelPairs:
    """One immutable class-pair vector per policy for a single original snapshot."""

    def __init__(self, original: npt.NDArray):
        self.original = original
        self.lock = Lock()
        self.entries: dict[tuple, tuple[bytes, tuple]] = {}

    def __reduce__(self):
        # Give each restored cache its own lock while retaining computed pairs.
        return type(self), (self.original,), {"entries": self.entries}


class ResourceCache:
    """Build canonical resources once and provide sliced metric arguments."""

    def __init__(
        self,
        plan: ExecutionPlan,
        provider: ExactResourceProvider,
        *,
        geodesic: bool,
    ) -> None:
        self.plan = plan
        self.provider = provider
        self.geodesic = geodesic
        self._values: dict[ResourceKey, Any] = {}
        self._records: dict[ResourceKey, ResourceRecord] = {}
        self.generation = 0

    def __setstate__(self, state):
        self.__dict__.update(state)
        for key, value in self._values.items():
            if key.space is Space.ORIGINAL or key.kind in _NEIGHBOR_TABLES:
                _freeze_resource(value)

    @property
    def records(self) -> dict[ResourceKey, ResourceRecord]:
        return dict(self._records)

    def prepare_original(self, points: npt.NDArray) -> None:
        self._prepare(Space.ORIGINAL, points)

    def freeze_original(self) -> None:
        """Make package-owned original-space arrays read-only before sharing."""

        for key, value in self._values.items():
            if key.space is Space.ORIGINAL:
                _freeze_resource(value)

    def fork_original(self, provider: ExactResourceProvider) -> ResourceCache:
        """Create an independent run cache sharing only immutable originals."""

        fork = type(self)(self.plan, provider, geodesic=self.geodesic)
        for key, record in self._records.items():
            if key.space is not Space.ORIGINAL:
                continue
            fork._records[key] = replace(record, details=dict(record.details))
            if key in self._values:
                fork._values[key] = self._values[key]
        return fork

    def begin_run(self) -> None:
        self.generation += 1
        self._invalidate(Space.EMBEDDED)
        self._invalidate(Space.PAIRED)

    def prepare_embedded(self, points: npt.NDArray) -> None:
        self._prepare(Space.EMBEDDED, points)

    def prepare_embedded_batch(
        self,
        points_batch: list[npt.NDArray],
    ) -> list[ResourceCache]:
        """Prepare isolated embedded caches through one provider-native batch."""

        if not points_batch:
            return []
        self.begin_run()
        caches = [self]
        for _ in points_batch[1:]:
            cache = self.fork_original(self.provider)
            cache.generation = self.generation
            caches.append(cache)

        batch_size = len(caches)
        for key in self.plan.resources_for(Space.EMBEDDED):
            started = perf_counter()
            prepared = [self._points_for(key, points) for points in points_batch]
            built_batch = self.provider.build_batch(
                key,
                prepared,
                distance_matrices=[
                    cache.distance_matrix(Space.EMBEDDED) for cache in caches
                ],
                condensed_pairs=[
                    cache.condensed_pairs(Space.EMBEDDED) for cache in caches
                ],
                working_memory_bytes=self.plan.resource_working_bytes.get(key),
                geodesic=False,
            )
            if len(built_batch) != batch_size:
                raise RuntimeError(
                    "Provider batch returned an unexpected number of resources "
                    f"({len(built_batch)} != {batch_size})"
                )
            elapsed_share = (perf_counter() - started) / batch_size
            for cache, built, points in zip(caches, built_batch, prepared, strict=True):
                cache._check_short_lengths(key, built, points)
                cache._store(key, built, elapsed_share)

        for key in self.plan.release_after_prepare.get(Space.EMBEDDED, ()):
            for cache in caches:
                cache._release(key)
        return caches

    def prepare_paired(
        self,
        orig: npt.NDArray,
        emb: npt.NDArray,
        metric_index: int | None = None,
        *,
        labels: npt.NDArray | None = None,
    ) -> None:
        """Build each paired resource at its first consumer, before scoring."""

        def needed(key: ResourceKey | None) -> bool:
            return (
                key is not None
                and key not in self._records
                and (
                    metric_index is None or self.plan.consumers[key][0] == metric_index
                )
            )

        orig_distance_matrix = self.distance_matrix(Space.ORIGINAL)
        emb_distance_matrix = self.distance_matrix(Space.EMBEDDED)
        orig_condensed = self.condensed_pairs(Space.ORIGINAL)
        emb_condensed = self.condensed_pairs(Space.EMBEDDED)
        for key in self.plan.resources_for(Space.PAIRED):
            if key.kind is not ResourceKind.EXPECTED_TNC:
                continue
            rank = self.plan.rank_comparison_plan
            share = getattr(self.provider, "build_shared_ranks", None)
            # Both outputs are budgeted in the cache. Build at the earlier
            # consumer and release each independently at its own last use.
            if (
                rank is not None
                and self.provider.name == "numpy"
                and share is not None
                and not self.geodesic
                and key not in self._records
                and rank.statistics_key not in self._records
                and (needed(key) or needed(rank.statistics_key))
            ):
                start = perf_counter()
                penalties, comparisons = share(
                    orig,
                    emb,
                    key,
                    rank,
                    orig_knn=self._values[rank.original_knn_key],
                    labels=labels if key.ca_ks else None,
                    work_bytes=self.plan.resource_working_bytes[key],
                )
                # Charge the shared traversal once.
                self._store(key, penalties, perf_counter() - start)
                self._store(rank.statistics_key, comparisons, 0.0)
            elif needed(key):
                start = perf_counter()
                built = self.provider.build_expected_tnc(
                    orig,
                    emb,
                    key.ks,
                    ca_ks=key.ca_ks,
                    labels=labels if key.ca_ks else None,
                    work_bytes=self.plan.resource_working_bytes[key],
                    geodesic=self.geodesic,
                )
                self._store(key, built, perf_counter() - start)
        pair_plan = self.plan.pair_plan
        if pair_plan is not None:
            if needed(pair_plan.statistics_key):
                start = perf_counter()
                built = self.provider.build_pair_statistics(
                    pair_plan,
                    orig,
                    emb,
                    orig_distance_matrix=orig_distance_matrix,
                    emb_distance_matrix=emb_distance_matrix,
                    orig_condensed=orig_condensed,
                    emb_condensed=emb_condensed,
                    geodesic=self.geodesic,
                    distance_exponents=(
                        self._stress_exponent(pair_plan.original_source_key, orig),
                        self._stress_exponent(pair_plan.embedded_source_key, emb),
                    ),
                )
                self._store(pair_plan.statistics_key, built, perf_counter() - start)
            if needed(pair_plan.ordered_statistics_key):
                if (
                    pair_plan.order_key is None
                    and pair_plan.strategy is not PairStrategy.EXTERNAL
                ):
                    raise RuntimeError("Ordered pair statistics require a pair order")
                start = perf_counter()
                built = self.provider.build_ordered_pair_statistics(
                    pair_plan,
                    (
                        self._values[pair_plan.order_key]
                        if pair_plan.order_key is not None
                        else None
                    ),
                    orig=orig,
                    emb=emb,
                    emb_distance_matrix=emb_distance_matrix,
                    emb_condensed=emb_condensed,
                    geodesic=self.geodesic,
                )
                self._store(
                    pair_plan.ordered_statistics_key,
                    built,
                    perf_counter() - start,
                )
            if pair_plan.strategy is PairStrategy.CONDENSED and all(
                key is None or key in self._records
                for key in (pair_plan.statistics_key, pair_plan.ordered_statistics_key)
            ):
                self._release(pair_plan.embedded_source_key)

        topographic_plan = self.plan.topographic_plan
        if topographic_plan is not None and needed(topographic_plan.statistics_key):
            start = perf_counter()
            built = self.provider.build_topographic_product_statistics(
                topographic_plan,
                orig,
                emb,
                orig_knn=self._values[topographic_plan.original_knn_key],
                emb_knn=self._values[topographic_plan.embedded_knn_key],
            )
            self._store(
                topographic_plan.statistics_key,
                built,
                perf_counter() - start,
            )

        rank_plan = self.plan.rank_comparison_plan
        if rank_plan is not None and needed(rank_plan.statistics_key):
            start = perf_counter()
            built = self.provider.build_rank_comparisons(
                rank_plan,
                orig,
                emb,
                orig_knn=self._values[rank_plan.original_knn_key],
                orig_distance_matrix=orig_distance_matrix,
                emb_distance_matrix=emb_distance_matrix,
            )
            self._store(rank_plan.statistics_key, built, perf_counter() - start)

        neighbor_plan = self.plan.neighbor_statistics_plan
        if neighbor_plan is not None and needed(neighbor_plan.statistics_key):
            start = perf_counter()
            built = self.provider.build_neighbor_statistics(
                neighbor_plan,
                orig_knn=self._values[neighbor_plan.original_knn_key],
                emb_knn=self._values[neighbor_plan.embedded_knn_key],
            )
            self._store(neighbor_plan.statistics_key, built, perf_counter() - start)

    def _invalidate(self, space: Space) -> None:
        self.provider.invalidate(space)
        for key in tuple(self._records):
            if key.space is space:
                self._values.pop(key, None)
                self._records.pop(key)

    def _check_short_lengths(self, key, built, points):
        if (
            key.kind not in {ResourceKind.CONDENSED_PAIRS, ResourceKind.DISTANCE_MATRIX}
            or (self.geodesic and key.space is Space.ORIGINAL)
            or self.provider.name != "numpy"
            or not any(
                self.plan.metric_plans[i].metric_id
                in {"stress", "scale_normalized_stress", "non_metric_stress"}
                for i in self.plan.consumers[key]
            )
        ):
            return
        from zadu.kernels.stress import repair_short_lengths

        right = points if key.kind is ResourceKind.DISTANCE_MATRIX else None
        repair_short_lengths(built.value, points, right)

    def _stress_exponent(self, key, points):
        if (
            key is None
            or key.kind
            not in {
                ResourceKind.CONDENSED_PAIRS,
                ResourceKind.DISTANCE_MATRIX,
                ResourceKind.PAIR_ORDER,
            }
            or (self.geodesic and key.space is Space.ORIGINAL)
        ):
            return 0
        consumers = {
            self.plan.metric_plans[i].metric_id for i in self.plan.consumers[key]
        }
        if consumers & {
            "stress",
            "scale_normalized_stress",
            "non_metric_stress",
        } and consumers <= {
            "non_metric_stress",
            "stress",
            "scale_normalized_stress",
            "pearson_r",
            "spearman_rho",
        }:
            from zadu.kernels.stress import point_exponent

            return point_exponent(points)
        return 0

    def _points_for(self, key, points):
        exponent = self._stress_exponent(key, points)
        if exponent:
            from zadu.kernels.stress import scale_points

            return scale_points(points, exponent)
        if (
            key.kind
            in {
                ResourceKind.CONDENSED_PAIRS,
                ResourceKind.DISTANCE_MATRIX,
                ResourceKind.PAIR_ORDER,
            }
            and not (self.geodesic and key.space is Space.ORIGINAL)
            and self.plan.consumers[key]
            and all(
                self.plan.metric_plans[i].metric_id in {"pearson_r", "spearman_rho"}
                for i in self.plan.consumers[key]
            )
        ):
            from zadu.kernels.pearson import scaled_points

            return scaled_points(points)
        return points

    def _prepare(self, space: Space, points: npt.NDArray) -> None:
        unscaled_pairs = None
        grouped = {ResourceKind.DENSITY: [], ResourceKind.CHAZAL: []}
        for key in self.plan.resources_for(space):
            if key in self._values:
                continue
            if key.kind in grouped:
                grouped[key.kind].append(key)
                continue
            distance_matrix = self.distance_matrix(space)
            start = perf_counter()
            prepared = self._points_for(key, points)
            # Pair order can create its own transient distance vector.
            # Repair short lengths there before the provider takes ranks.
            options = {}
            if (
                key.kind is ResourceKind.PAIR_ORDER
                and self.provider.name == "numpy"
                and self.plan.pair_plan.stress_ties
            ):
                options["check_short"] = True
            built = self.provider.build(
                key,
                prepared,
                distance_matrix=distance_matrix,
                condensed_pairs=self.condensed_pairs(space),
                working_memory_bytes=self.plan.resource_working_bytes.get(key),
                geodesic=self.geodesic and space is Space.ORIGINAL,
                **options,
            )
            self._check_short_lengths(key, built, prepared)
            # Stress and correlation may use different distance units.
            if key.kind is ResourceKind.CONDENSED_PAIRS and prepared is points:
                unscaled_pairs = built.value
            self._store(key, built, perf_counter() - start)
        shared = getattr(self.provider, "build_triangular_profiles", None)
        if (
            shared is not None
            and self.provider.name == "numpy"
            and len(points) >= 256
            and self.distance_matrix(space) is None
            and not (self.geodesic and space is Space.ORIGINAL)
        ):
            keys = grouped[ResourceKind.DENSITY] + grouped[ResourceKind.CHAZAL]
            if keys:
                start = perf_counter()
                results = shared(
                    keys,
                    points,
                    min(self.plan.resource_working_bytes[k] for k in keys),
                    condensed_pairs=unscaled_pairs,
                )
                if results is not None:
                    share = (perf_counter() - start) / len(keys)
                    for key, built in zip(keys, results, strict=True):
                        self._store(key, built, share)
                    grouped.clear()
        for kind, keys in grouped.items():
            if not keys:
                continue
            distance_matrix = self.distance_matrix(space)
            working_memory_bytes = max(
                self.plan.resource_working_bytes[key] for key in keys
            )
            start = perf_counter()
            if self.provider.name == "numpy":
                build = (
                    self.provider.build_densities
                    if kind is ResourceKind.DENSITY
                    else self.provider.build_chazal
                )
                results = build(
                    tuple(keys),
                    points,
                    distance_matrix=distance_matrix,
                    working_memory_bytes=working_memory_bytes,
                    geodesic=self.geodesic and space is Space.ORIGINAL,
                )
            else:
                results = [
                    self.provider.build(
                        key,
                        points,
                        distance_matrix=distance_matrix,
                        condensed_pairs=self.condensed_pairs(space),
                        working_memory_bytes=working_memory_bytes,
                        geodesic=self.geodesic and space is Space.ORIGINAL,
                    )
                    for key in keys
                ]
            elapsed_share = (perf_counter() - start) / len(keys)
            for key, built in zip(keys, results, strict=True):
                self._store(key, built, elapsed_share)
        for key in self.plan.release_after_prepare.get(space, ()):
            self._release(key)

    def _store(self, key, built, elapsed: float) -> None:
        if key.kind in _NEIGHBOR_TABLES:
            _freeze_resource(built.value)
        self._values[key] = built.value
        self._records[key] = ResourceRecord(
            key=key,
            provider=built.implementation,
            dtype=resource_dtype(built.value),
            build_seconds=elapsed,
            bytes=resource_nbytes(built.value),
            generation=self.generation,
            details=dict(built.details),
        )

    def _release(self, key: ResourceKey | None) -> None:
        if key is None or key not in self._records:
            return
        self._values.pop(key, None)
        self._records[key].released = True

    def release_after(self, metric_index: int) -> None:
        """Release ephemeral resources after their final metric consumer."""

        for key, consumers in self.plan.consumers.items():
            if not consumers or consumers[-1] != metric_index:
                continue
            if key.kind in {
                ResourceKind.PAIR_STATISTICS,
                ResourceKind.ORDERED_PAIR_STATISTICS,
                ResourceKind.TOPOGRAPHIC_PRODUCT_STATISTICS,
                ResourceKind.EXPECTED_TNC,
                ResourceKind.RANK_COMPARISONS,
                ResourceKind.NEIGHBOR_STATISTICS,
            }:
                self._release(key)

    def get(self, request: ResourceRequest) -> Any:
        key = self.plan.resolve(request)
        value = self._values[key]
        if request.kind is ResourceKind.EXPECTED_TNC:
            if request.class_aware:
                return value[len(key.ks) + key.ca_ks.index(request.k)]
            return value[key.ks.index(request.k)]
        if request.kind in {
            ResourceKind.DISTANCE_MATRIX,
            ResourceKind.CONDENSED_PAIRS,
            ResourceKind.PAIR_STATISTICS,
            ResourceKind.ORDERED_PAIR_STATISTICS,
            ResourceKind.TOPOGRAPHIC_PRODUCT_STATISTICS,
            ResourceKind.DENSITY,
            ResourceKind.CHAZAL,
            ResourceKind.CONDITIONAL,
            ResourceKind.KL_OUTPUT,
            ResourceKind.RANK_COMPARISONS,
            ResourceKind.NEIGHBOR_STATISTICS,
        }:
            return value
        if request.kind in {ResourceKind.KNN, ResourceKind.STABLE_KNN}:
            indices = value.indices if isinstance(value, NeighborRanking) else value
            return indices[:, : request.k].view(_PlannedPrefix)
        if not isinstance(value, NeighborRanking):
            raise RuntimeError("A neighbor-ranking request resolved to invalid data")
        return NeighborRanking(value.indices[:, : request.k], value.ranking)

    def arguments_for(self, metric_plan: MetricPlan) -> dict[str, Any]:
        arguments: dict[str, Any] = {}
        for binding in metric_plan.bindings:
            values = [self.get(request) for request in binding.requests]
            if binding.requirement.kind is ResourceKind.NEIGHBOR_RANKING:
                flattened = []
                for value in values:
                    flattened.extend((value.indices, value.ranking))
                arguments[binding.requirement.argument] = tuple(flattened)
            elif len(values) == 1:
                arguments[binding.requirement.argument] = values[0]
            else:
                arguments[binding.requirement.argument] = tuple(values)
        return arguments

    def distance_matrix(self, space: Space) -> npt.NDArray | None:
        for key, value in self._values.items():
            if key.space is space and key.kind is ResourceKind.DISTANCE_MATRIX:
                return value
        return None

    def original_pair_order(self) -> PairOrder | None:
        """Return the resident order shared by rank and monotone-fit objectives."""
        plan = self.plan.pair_plan
        if plan is None or plan.order_key is None:
            return None
        return self._values.get(plan.order_key)

    def condensed_pairs(self, space: Space) -> npt.NDArray | None:
        for key, value in self._values.items():
            if key.space is space and key.kind is ResourceKind.CONDENSED_PAIRS:
                return value
        return None

    def neighbor_indices(self, space: Space) -> npt.NDArray | None:
        for key, value in self._values.items():
            if key.space is not space:
                continue
            if key.kind is ResourceKind.NEIGHBOR_RANKING:
                return value.indices
            if key.kind in {ResourceKind.KNN, ResourceKind.STABLE_KNN}:
                return value
        return None

    def ranking(self, space: Space) -> npt.NDArray | None:
        for key, value in self._values.items():
            if key.space is space and key.kind is ResourceKind.NEIGHBOR_RANKING:
                return value.ranking
        return None
