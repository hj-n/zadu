from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from math import fsum

import hdbscan
import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans

from zadu.kernels import snc

from .knn import checked_prefix, knn
from .validation import (
    positive_count,
    resolve_neighbor_k,
    validate_positive_real,
    validate_snc_options,
    validate_snc_strategy,
)


class SNCCPU:
    """CPU implementation of Steadiness & Cohesiveness (SNC).

    Both directions consume one random stream in iteration order.
    """

    def __init__(
        self,
        raw: npt.NDArray,
        emb: npt.NDArray,
        iteration: int = 150,
        walk_num_ratio: float = 0.3,
        alpha: float = 0.1,
        k: int | None = None,
        cluster_strategy: str = "hdbscan",
        random_state: int | np.random.Generator | None = None,
        n_jobs: int = 1,
        working_memory_bytes: int | None = None,
        mode: str = "theoretical",
        tie_method: str = "index",
    ) -> None:
        self.raw = np.asarray(raw)
        self.emb = np.asarray(emb)

        if self.raw.shape[0] != self.emb.shape[0]:
            raise ValueError("raw and emb must have the same number of rows")
        if self.raw.shape[0] < 2:
            raise ValueError("At least 2 points are required for SNC")

        self.n = self.raw.shape[0]
        iteration = positive_count(iteration, "iteration")
        n_jobs = positive_count(n_jobs, "n_jobs")
        cluster_strategy = validate_snc_strategy(cluster_strategy)
        walk_num_ratio = validate_positive_real(walk_num_ratio, "walk_num_ratio")
        alpha = validate_positive_real(alpha, "alpha")
        if working_memory_bytes is not None:
            if isinstance(working_memory_bytes, bool) or not isinstance(
                working_memory_bytes, (int, np.integer)
            ):
                raise TypeError("working_memory_bytes must be an integer or None")
            if working_memory_bytes < 1:
                raise ValueError("working_memory_bytes must be at least 1")

        self.iteration = int(iteration)
        self.walk_num = max(1, int(self.n * walk_num_ratio))
        self.alpha = float(alpha)
        self.k = resolve_neighbor_k(self.n, k, "optional_neighbor")
        validate_snc_options(self.k, mode, tie_method)
        self.mode = mode
        self.cluster_strategy = cluster_strategy
        self.n_jobs = min(int(n_jobs), self.iteration)
        self.working_memory_bytes = (
            None if working_memory_bytes is None else int(working_memory_bytes)
        )
        if isinstance(random_state, np.random.Generator):
            self.rng = random_state
        elif random_state is None:
            # Preserve the legacy package's global NumPy RNG behavior.
            self.rng = np.random
        else:
            self.rng = np.random.RandomState(random_state)

        self.scales = None
        self.info = {}
        self.local = {}
        self.raw_knn: npt.NDArray | None = None
        self.emb_knn: npt.NDArray | None = None
        self.raw_snn: csr_matrix | None = None
        self.emb_snn: csr_matrix | None = None
        self.raw_knn_similarity: npt.NDArray | None = None
        self.emb_knn_similarity: npt.NDArray | None = None

        self.record = False
        self.stead_score: float | None = None
        self.cohev_score: float | None = None

    def fit(
        self,
        record_vis_info: bool = False,
        knn_info: tuple[npt.NDArray, npt.NDArray] | None = None,
    ) -> None:
        self.record = record_vis_info

        if knn_info is None:
            self.raw_knn = knn(self.raw, self.k)
            self.emb_knn = knn(self.emb, self.k)
        else:
            if not isinstance(knn_info, tuple) or len(knn_info) != 2:
                raise TypeError("knn_info must be a (raw_knn, emb_knn) tuple")
            self.raw_knn = checked_prefix(
                knn_info[0], self.n, self.k, name="raw knn_info"
            )
            self.emb_knn = checked_prefix(
                knn_info[1], self.n, self.k, name="emb knn_info"
            )

        if self.working_memory_bytes is not None:
            required = self.estimate_graph_bytes(
                self.n, self.k
            ) + self.n_jobs * self.estimate_iteration_bytes(
                self.n, self.k, self.walk_num
            )
            if required > self.working_memory_bytes:
                raise MemoryError(
                    "SNC sparse graph working set exceeds its memory budget "
                    f"({required} > {self.working_memory_bytes})"
                )

        self.info.clear()
        self.local.clear()
        self.stead_score = self.cohev_score = None
        self.scales = None
        legacy = self.mode == "legacy"
        self.raw_snn = snc.weighted_snn(self.raw_knn, legacy)
        self.emb_snn = snc.weighted_snn(self.emb_knn, legacy)
        self.raw_peak, self.emb_peak = int(self.raw_snn.max()), int(self.emb_snn.max())
        for space, graph, ids, peak in (
            ("raw", self.raw_snn, self.raw_knn, self.raw_peak),
            ("emb", self.emb_snn, self.emb_knn, self.emb_peak),
        ):
            values = self._neighbor_similarities(graph, ids)
            if not peak or not values.any():
                raise ValueError(f"SnC cannot expand in {space} space. Increase k")
            if space == "raw":
                self.raw_knn_similarity = values / peak
            else:
                self.emb_knn_similarity = values / peak
        self.scales = (
            (1.0, 1.0)
            if self.mode == "theoretical"
            else snc.observed_scales(
                self.raw_snn, self.emb_snn, self.raw_peak, self.emb_peak, self.alpha
            )
        )

    def steadiness(self) -> float:
        if self.scales is None:
            raise RuntimeError("Call fit() before computing steadiness")
        self.stead_score = self._measure("steadiness", self.scales[0])
        return self.stead_score

    def cohesiveness(self) -> float:
        if self.scales is None:
            raise RuntimeError("Call fit() before computing cohesiveness")
        self.cohev_score = self._measure("cohesiveness", self.scales[1])
        return self.cohev_score

    def local_scores(self):
        if not self.record:
            raise RuntimeError("record_vis_info=False; local scores are unavailable")
        if self.stead_score is None or self.cohev_score is None:
            raise RuntimeError("Compute steadiness() and cohesiveness() first")
        out = []
        for name, other in (
            ("steadiness", self.cohev_score),
            ("cohesiveness", self.stead_score),
        ):
            strength, counts = self.local[name]
            values = strength / (strength.max() or 1.0)
            if self.mode == "legacy":
                values *= max(1.0, 2 * (1 - other))
            else:
                values[counts == 0] = np.nan
            out.append(1 - values)
        return tuple(out)

    def diagnostics(self):
        result = {}
        for name, stats in self.info.items():
            entry = result[name] = dict(stats)
            if self.record:
                strength, counts = self.local[name]
                entry.update(
                    strength=strength.tolist(),
                    observations=counts.tolist(),
                    observed=(counts > 0).tolist(),
                )
        return result

    @staticmethod
    def estimate_graph_bytes(n_samples: int, k: int) -> int:
        """Conservative storage estimate for two weighted sparse SNN graphs."""

        entries_per_graph = n_samples * n_samples
        return int(entries_per_graph * snc.GRAPH_BYTES_PER_CELL + 2 * n_samples * k * 8)

    @staticmethod
    def estimate_iteration_bytes(n_samples: int, k: int, walk_num: int) -> int:
        """Conservative private working set for one independent iteration."""

        cluster_size = min(n_samples, walk_num + k + 1)
        return int(max(1, snc.ITERATION_BYTES_PER_CELL * cluster_size * cluster_size))

    @staticmethod
    def _neighbor_similarities(
        snn: csr_matrix,
        indices: npt.NDArray,
    ) -> npt.NDArray:
        rows = np.repeat(np.arange(indices.shape[0]), indices.shape[1])
        values = np.asarray(snn[rows, indices.reshape(-1)]).reshape(-1)
        return values.reshape(indices.shape)

    def _extract_cluster(
        self,
        mode: str,
        walk_num: int,
        seed_idx: int | None = None,
        rng=None,
    ) -> npt.NDArray:
        if mode == "steadiness":
            knn_info = self.emb_knn
            knn_similarity = self.emb_knn_similarity
        else:
            knn_info = self.raw_knn
            knn_similarity = self.raw_knn_similarity

        if knn_info is None or knn_similarity is None:
            raise RuntimeError("fit() must run before cluster extraction")

        if seed_idx is None:
            seed_idx = self._random_integer(self.n, rng)
        cluster_member: set[int] = {seed_idx}
        current_queue: deque[int] = deque([seed_idx])

        visit_num = 0
        while visit_num < walk_num:
            if not current_queue:
                break
            i = current_queue.popleft()
            source = self.rng if rng is None else rng
            accept = source.random(self.k) > 1 - knn_similarity[i]
            for j in knn_info[i, accept]:
                jj = int(j)
                current_queue.append(jj)
                cluster_member.add(jj)
                visit_num += 1

        return np.array(list(cluster_member), dtype=np.int64)

    def _seed_can_expand(self, mode: str, seed_idx: int) -> bool:
        if mode == "steadiness":
            knn_similarity = self.emb_knn_similarity
        else:
            knn_similarity = self.raw_knn_similarity

        if knn_similarity is None:
            raise RuntimeError("fit() must run before cluster extraction")
        return bool(np.any(knn_similarity[seed_idx] > 0))

    @staticmethod
    def _sample_similarity(graph, ids):
        return graph[ids][:, ids].toarray()

    def _clustering(
        self,
        mode: str,
        indices: npt.NDArray,
        random_state: int | None = None,
    ) -> npt.NDArray:
        if mode == "steadiness":
            snn_matrix = self.raw_snn
            data = self.raw
        else:
            snn_matrix = self.emb_snn
            data = self.emb

        if snn_matrix is None:
            raise RuntimeError("fit() must run before clustering")

        if self.cluster_strategy == "hdbscan":
            cluster_similarity = self._sample_similarity(snn_matrix, indices)
            peak = self.raw_peak if mode == "steadiness" else self.emb_peak
            similarity = cluster_similarity / peak
            if self.alpha < np.finfo(float).tiny:
                cluster_dist = 2.0**-800 / (similarity + self.alpha)
            else:
                cluster_dist = 1.0 / (similarity + self.alpha)
            np.fill_diagonal(cluster_dist, 0)
            clusterer = hdbscan.HDBSCAN(metric="precomputed", allow_single_cluster=True)
            clusterer.fit(cluster_dist)
            return clusterer.labels_

        if self.cluster_strategy == "kmeans":
            k_val = max(2, int(np.sqrt(len(indices))))
        else:
            k_val = int(self.cluster_strategy.split("-")[0])
        clusterer = KMeans(
            n_clusters=min(k_val, len(indices)),
            n_init="auto",
            random_state=random_state,
        )
        return clusterer.fit_predict(np.asarray(data[indices], dtype=np.float64))

    def _random_integer(self, high: int, rng=None) -> int:
        source = self.rng if rng is None else rng
        if isinstance(source, np.random.Generator):
            return int(source.integers(high))
        return int(source.randint(high))

    @staticmethod
    def _separate_cluster_labels(
        cluster_indices: npt.NDArray, clustering_result: npt.NDArray
    ) -> list[list[int]]:
        cluster_num = int(np.max(clustering_result)) + 1
        clusters = [[] for _ in range(cluster_num)]
        for idx, cluster_idx in enumerate(clustering_result):
            point_idx = int(cluster_indices[idx])
            if cluster_idx >= 0:
                clusters[int(cluster_idx)].append(point_idx)
            else:
                clusters.append([point_idx])
        return clusters

    @staticmethod
    def _cluster_sums(graph, ids, starts):
        return snc.block_sums(graph, ids, starts)

    def _measure(self, mode, scale):
        losses = []
        total = positive = 0
        log = snc.Registrations(self.n) if self.record else None

        def run_iteration(iteration_input):
            return self._measure_single_iter(mode, scale, iteration_input)

        def accumulate(results):
            nonlocal total, positive
            for loss, weight, pos, event in results:
                total += weight
                positive += pos
                losses.append(loss)
                if event is not None:
                    log.add(*event)

        if self.n_jobs == 1:
            for _ in range(self.iteration):
                accumulate((run_iteration(self._prepare_iteration(mode)),))
        else:
            with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
                remaining = self.iteration
                while remaining:
                    batch_size = min(self.n_jobs, remaining)
                    iteration_inputs = [
                        self._prepare_iteration(mode) for _ in range(batch_size)
                    ]
                    accumulate(executor.map(run_iteration, iteration_inputs))
                    remaining -= batch_size

        weight = positive if self.mode == "legacy" else total
        reason = None
        if not weight:
            if self.mode == "legacy":
                score = 1.0
            else:
                score = float("nan")
                reason = "no_comparable_pairs"
        elif not scale and positive:
            score = float("nan")
            reason = "zero_observed_range"
        else:
            score = 1.0 - fsum(losses) / weight
        self.info[mode] = dict(
            total_weight=total, positive_weight=positive, reason=reason
        )
        if log is not None:
            self.local[mode] = log.finish()
        return score

    def _prepare_iteration(self, mode: str) -> tuple[npt.NDArray, int | None]:
        """Consume legacy RNG serially and return immutable iteration inputs."""

        for _ in range(max(100, self.n * 10)):
            seed_idx = self._random_integer(self.n)
            if not self._seed_can_expand(mode, seed_idx):
                continue
            for _ in range(1_000):
                cluster_indices = self._extract_cluster(
                    mode,
                    self.walk_num,
                    seed_idx=seed_idx,
                )
                if cluster_indices.size > 1:
                    break
            else:
                continue
            break
        else:
            raise RuntimeError(
                "SNC could not extract a multi-point cluster; increase k or "
                "walk_num_ratio"
            )

        cluster_random_state = None
        if self.cluster_strategy != "hdbscan":
            cluster_random_state = self._random_integer(np.iinfo(np.int32).max)
        return cluster_indices, cluster_random_state

    def _measure_single_iter(self, mode, scale, iteration_input):
        ids, seed = iteration_input
        labels = self._clustering(mode, ids, seed)
        clusters = [
            group for group in self._separate_cluster_labels(ids, labels) if group
        ]
        if len(clusters) < 2:
            return 0.0, 0, 0, None
        sizes = np.array(list(map(len, clusters)), dtype=np.int64)
        ordered = np.concatenate(clusters)
        starts = sizes.cumsum() - sizes
        i, j = np.tril_indices(len(sizes), -1)
        weights = sizes[i] * sizes[j]
        x = self._cluster_sums(self.raw_snn, ordered, starts)[i, j]
        y = self._cluster_sums(self.emb_snn, ordered, starts)[i, j]
        mx, my = self.raw_peak, self.emb_peak
        if mode == "cohesiveness":
            x, y, mx, my = y, x, my, mx
        loss, positive = snc.relative_loss(
            x, y, mx, my, weights, self.alpha, observed=self.mode != "theoretical"
        )
        if scale:
            loss /= scale
        contributions = weights * loss
        event = None
        if self.record:
            groups = np.repeat(np.arange(len(sizes)), sizes)
            values = np.zeros((len(sizes),) * 2)
            include = np.zeros_like(values, dtype=bool)
            values[i, j] = contributions
            include[i, j] = positive if self.mode == "legacy" else True
            event = ordered, groups, values, include
        return (
            float(contributions.sum()),
            int(weights.sum()),
            int(weights[positive].sum()),
            event,
        )
