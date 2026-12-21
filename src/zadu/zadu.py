"""Scheduled execution of ZADU dimensionality-reduction metrics."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from numbers import Integral
from time import perf_counter
from typing import Any, ClassVar

import numpy as np

from .backends import NumpyResourceProvider, create_resource_provider
from .engine.batching import BatchExecutionPlan, build_batch_execution_plan
from .engine.config import ExecutionConfig
from .engine.errors import EmbeddingExecutionError
from .engine.planner import build_execution_plan
from .engine.resolve import resolve_specs
from .engine.resources import OriginalLabelPairs, ResourceCache, ResourceKind, Space
from .engine.result import build_many_run_info, build_run_info, build_stream_run_info
from .engine.streaming import EmbeddingResult
from .engine.workspace import gap_workspace, procrustes_workspace
from .measures.utils.validation import (
    as_finite_2d,
    validate_labels,
)
from .registry import METRIC_BY_ALIAS


class ZADU:
    """Evaluate one or more projections with registered exact metrics."""

    ABBREVIATIONS: ClassVar[dict[str, str]] = {
        alias: metric.id for alias, metric in METRIC_BY_ALIAS.items()
    }
    DEFAULT_K = 20

    def __init__(
        self,
        spec_list,
        orig,
        return_local: bool = False,
        verbose: bool = False,
        geodesic: bool = False,
        max_memory_bytes: int | None = None,
        execution: ExecutionConfig | None = None,
    ):
        self.return_local = bool(return_local)
        self.verbose = bool(verbose)
        self.geodesic = bool(geodesic)
        self.execution = self._resolve_execution(execution, max_memory_bytes)
        self.max_memory_bytes = self.execution.memory_budget_bytes

        # Resources and metrics must observe the same original-space snapshot.
        # A read-only view alone still aliases a caller-owned writable array.
        self.orig = np.array(as_finite_2d(orig, "orig"), copy=True)
        self.orig.flags.writeable = False
        self.emb = None
        self.label = None
        self.last_run_info: dict[str, Any] | None = None

        # Compatibility views backed by the typed resource cache.
        self.distance_matrices_flag = False
        self.ranking_k = -1
        self.knn_orig_k = -1
        self.knn_both_k = -1
        self.knn_emb_k = -1
        self.orig_distance_matrix = None
        self.emb_distance_matrix = None
        self.orig_knn_ranking = None
        self.emb_knn_ranking = None
        self.orig_knn_indices = None
        self.emb_knn_indices = None

        self._metrics = resolve_specs(spec_list, len(self.orig))
        self._label_pairs = (
            OriginalLabelPairs(self.orig)
            if self.max_memory_bytes is None
            and any(d.alias == "l_tnc" for d in self._definitions)
            else None
        )
        # Reusable requests retain omissions and explicit automatic values.
        # Only the plan and run diagnostics should contain dataset-specific defaults.
        self.spec_list = deepcopy(
            [
                {"id": metric.definition.id, "params": spec.get("params") or {}}
                for metric, spec in zip(self._metrics, spec_list, strict=True)
            ]
        )
        self._provider = create_resource_provider(self.execution)
        provider_working_memory = getattr(
            self._provider,
            "working_memory_bytes",
            None,
        )
        self._execution_plan = build_execution_plan(
            self._metrics,
            n_samples=self.orig.shape[0],
            original_dimension=self.orig.shape[1],
            memory_budget=self.max_memory_bytes,
            geodesic=self.geodesic,
            backend=self._provider.name,
            resource_dtype_bytes=np.dtype(self._provider.dtype).itemsize,
            provider_working_memory=provider_working_memory,
            pair_order_strategy=self.execution.pair_order_strategy,
            temporary_directory=self.execution.temporary_directory,
            temporary_budget=self.execution.temporary_budget_bytes,
        )
        self._sync_plan_views()
        self.distance_matrices_flag = any(
            key.kind is ResourceKind.DISTANCE_MATRIX
            for key in self._execution_plan.resources
        )
        self.estimated_cache_bytes = self._estimate_cache_bytes()
        if (
            self.max_memory_bytes is not None
            and self.estimated_cache_bytes > self.max_memory_bytes
        ):
            raise MemoryError(
                "Estimated ZADU cache size exceeds max_memory_bytes "
                f"({self.estimated_cache_bytes} > {self.max_memory_bytes})"
            )
        if (
            self.max_memory_bytes is not None
            and self._execution_plan.planned_peak_bytes > self.max_memory_bytes
        ):
            raise MemoryError(
                "Estimated ZADU cache size or peak working memory exceeds "
                "max_memory_bytes "
                f"({self._execution_plan.planned_peak_bytes} > "
                f"{self.max_memory_bytes})"
            )

        self._resource_execution_plan = self._execution_plan
        self._resource_cache = ResourceCache(
            self._execution_plan,
            self._provider,
            geodesic=self.geodesic,
        )
        self._prepare_original_space()

    @property
    def _definitions(self):
        return tuple(metric.definition for metric in self._metrics)

    def __setstate__(self, state):
        self.__dict__.update(state)
        # NumPy copies and some pickle protocols discard read-only flags.
        self.orig.flags.writeable = False

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_training_labels", None)
        state.pop("_pair_target", None)
        state.pop("_cadi_target", None)
        state.pop("_kl_target", None)
        state.pop("_density_target", None)
        state.pop("_chazal_target", None)
        state.pop("_proc_target", None)
        state.pop("_metal_proc_target", None)
        state.pop("_rank_target", None)
        state.pop("_metal_rank_target", None)
        state.pop("_nd_target", None)
        state.pop("_metal_nd_target", None)
        state.pop("_srho_target", None)
        state.pop("_l_tnc_target", None)
        state.pop("_topo_target", None)
        state.pop("_gi_target", None)
        return state

    def loss(self, emb, *, label=None, objective=None, temperature=None):
        """Return a scalar PyTorch objective for one measure (experimental).

        Supply one full embedding as a float32 or float64 PyTorch tensor.
        The scalar has the same dtype and device. Pass one label per row
        for "ca_tnc", "l_tnc", "nh", "dsc", "ivm" and "cadi" only.

        Use squared scores for "stress", "sn_stress" and "nm_stress",
        1 - r for "pr",
        or KL in nats for "kl_div" with method="density" (default),
        method="sne" (sum over rows) or method="tsne" and scale="none".
        "dtm" uses density L1 ("topoae") or mean absolute differences
        of normalized distance profiles ("chazal").
        For "ivm", pass fixed class labels with label= to minimize
        1 - Silhouette, within / total scatter ("calinski_harabasz"),
        or the Davies-Bouldin score ("davies_bouldin").
        For "cadi", pass label= to minimize the selected angular score.
        Use an integer random_seed for repeatable samples across loss calls.
        "proc" uses the local Procrustes score with a first-order derivative.
        For "tnc" use objective="trustworthiness", "continuity", or
        "mean" (default). For "ca_tnc" use the same objectives with label=
        to penalize cross-class gains and same-class losses. For "mrre" use "false", "missing", or "mean"
        (default). For "lcmc" omit objective to minimize one minus soft
        neighborhood overlap. For "nh" pass label= and omit objective to minimize
        the soft fraction of differently labeled neighbors.
        For "nd" minimize squared soft neighbor dissimilarity using the
        same temperature in both spaces and the specified graph mode.
        These first-order surrogates use temperature=0.05
        by default in row RMS units. Projected ties are smoothed.
        For "srho" minimize one minus soft Spearman correlation. Its
        temperature defaults to 0.05 in global pair distance RMS units.
        For "dsc" pass label= and minimize soft nearest-centroid failure.
        Temperature defaults to 0.05 in mean squared radius units. Both
        tie methods use half credit for a zero margin during training.
        For "l_tnc" use the same objectives as "tnc" with label=.
        DSC uses matched soft scores with temperature=0.05 by default.
        CH-A differentiates the pair score directly and takes no temperature.
        For "topo" minimize the squared signed Topographic Product.
        Recompute projected neighbors for every call and differentiate
        log distances with those indices fixed. Omit temperature.
        For "gi" use objective="fixed" (default) for the current Delaunay
        faces or "soft" for weighted candidates (temperature defaults to 0.05).
        The loss may cache fixed original-space data and label partitions.
        Use measure() for the original score.
        """
        self._validate_objective("loss", objective, temperature)
        from ._pair_loss import pair_loss

        return pair_loss(
            self, emb, label=label, objective=objective, temperature=temperature
        )

    def _validate_objective(self, method, objective, temperature):
        if len(self._metrics) != 1 or self._definitions[0].alias not in {
            "stress",
            "sn_stress",
            "pr",
            "kl_div",
            "dtm",
            "ivm",
            "cadi",
            "proc",
            "nm_stress",
            "tnc",
            "ca_tnc",
            "mrre",
            "lcmc",
            "nh",
            "nd",
            "srho",
            "dsc",
            "l_tnc",
            "topo",
            "gi",
        }:
            raise NotImplementedError(
                f"{method}() requires exactly one 'stress', 'sn_stress', 'pr', 'kl_div', 'dtm', 'ivm', 'cadi', 'proc', 'nm_stress', 'tnc', 'ca_tnc', 'mrre', 'lcmc', 'nh', 'nd', 'srho', 'dsc', 'l_tnc', 'topo' or 'gi' specification"
            )
        metric = self._definitions[0].alias
        params = self._metrics[0].params
        if metric == "gi":
            if objective is not None and (
                not isinstance(objective, str) or objective not in ("fixed", "soft")
            ):
                raise ValueError("GI objective must be 'fixed' or 'soft'")
            if temperature is not None and objective != "soft":
                raise ValueError("GI temperature requires objective='soft'")
        elif objective is not None and metric not in {"tnc", "ca_tnc", "l_tnc", "mrre"}:
            raise ValueError(
                "objective is only available for tnc, ca_tnc, l_tnc, mrre and gi"
            )
        if temperature is not None and metric not in {
            "tnc",
            "ca_tnc",
            "mrre",
            "lcmc",
            "nh",
            "nd",
            "srho",
            "dsc",
            "l_tnc",
            "gi",
        }:
            raise ValueError(
                "temperature is only available for tnc, ca_tnc, mrre, lcmc, nh, nd, srho, dsc, soft gi and l_tnc with DSC"
            )
        if metric == "l_tnc" and params["cvm"] == "ch_a" and temperature is not None:
            raise ValueError("CH-A does not use temperature")
        if metric == "kl_div" and params.get("scale") == "optimal":
            raise NotImplementedError(
                f"{method}() requires scale='none' for KL with method='tsne'"
            )
        if self.max_memory_bytes is not None:
            raise NotImplementedError(
                f"Full-batch {method}() cannot enforce a memory budget"
            )

    def optimize(
        self,
        init="pca",
        *,
        label=None,
        n_components=None,
        steps=200,
        lr=0.1,
        random_state=None,
        return_history=False,
        objective=None,
        temperature=None,
        device="cpu",
    ):
        """Optimize a full embedding with Adam (experimental).

        Start from "pca", "random", or a copy of caller-supplied coordinates.
        Generated embeddings default to two components. Only "random" uses
        random_state. The default device="cpu" uses PyTorch float64.
        Use device="mps" for 2D float32 Adam on Apple GPUs with stress,
        sn_stress, pr, kl_div (tsne, scale="none"), tnc, ca_tnc, mrre,
        lcmc, nh, nd, dtm (topoae), ivm (silhouette), dsc, cadi and proc.
        For nm_stress the isotonic fit runs on CPU. For srho, topo, l_tnc
        and gi the CPU computes the objective and gradient, with Adam on MPS.
        The result is a NumPy array in the training dtype.
        Unsupported kernel sizes and sensitive steps use the existing
        checked loss calculation, which may involve CPU work.

        Pass label= for "ca_tnc", "l_tnc", "nh", "dsc", "ivm" and "cadi" only.
        The objective and temperature options follow loss().
        Sampled CADI draws once per optimization, controlled by random_seed
        in the specification independently of random_state.
        Return a NumPy array, or (array, history) with return_history=True.
        Each history list has steps + 1 entries including the starting
        coordinates. The array is the final iterate except for "gi" below.
        "loss" is the minimized objective. Score keys for exact objectives
        include "stress", "scale_normalized_stress", "non_metric_stress",
        "pearson_r", "kl_divergence", "distance_to_measure", "procrustes",
        "silhouette", "calinski_harabasz", "davies_bouldin" and
        "class_angular_distortion_index".
        For "tnc" and "mrre", history includes the selected
        soft_trustworthiness and/or
        soft_continuity, or soft_mrre_false and/or soft_mrre_missing.
        For "ca_tnc" pass label= and select the same objective as "tnc".
        History includes soft_ca_trustworthiness and/or soft_ca_continuity.
        For "lcmc" history contains loss and chance-corrected soft_lcmc.
        For "nh" history contains loss and soft_neighborhood_hit.
        For "nd" history contains loss and soft_neighbor_dissimilarity.
        For "srho" history contains loss and soft_spearman_rho.
        For "dsc" history contains loss and soft_distance_consistency.
        For "l_tnc" pass label=. History includes both label_trustworthiness
        and label_continuity even for single-direction training. DSC
        prefixes both keys with soft_.
        For "topo" history records loss and the signed topographic_product.
        For "gi" return the earliest iterate with minimum exact gap_index.
        History contains every loss and gap_index, including the final trial.
        Use measure() for independent evaluation.
        """
        self._validate_objective("optimize", objective, temperature)
        from ._optimization import optimize

        return optimize(
            self,
            init,
            label=label,
            n_components=n_components,
            steps=steps,
            lr=lr,
            random_state=random_state,
            return_history=return_history,
            direction=objective,
            device=device,
            temperature=temperature,
        )

    def measure(self, emb, label=None):
        """Compute every configured metric for *emb* in specification order."""

        emb_array = self._validate_embedding(emb, "emb")
        label_array = self._validate_measure_label(label)
        self._configure_metric_workspaces(emb_array.shape[1], emb_array.dtype.itemsize)
        self._discard_previous_embedding()
        self.last_run_info = None
        result, run_info = self._measure_validated(emb_array, label_array)
        self.last_run_info = run_info
        return result

    def measure_many(self, embeddings, labels=None):
        """Compute every metric for an ordered collection of projections.

        Immutable original-space resources are shared across every projection.
        Collection concurrency is opt-in through ``embedding_workers`` and is
        capped by the configured memory budget. ``labels`` is one optional
        label vector shared by the collection.
        """

        if isinstance(embeddings, (str, bytes)):
            raise TypeError("embeddings must be an iterable of 2D arrays")
        if isinstance(embeddings, np.ndarray) and embeddings.ndim == 2:
            raise ValueError(
                "embeddings must contain multiple 2D arrays; "
                "use measure() for one embedding"
            )
        try:
            raw_embeddings = list(embeddings)
        except TypeError as exc:
            raise TypeError("embeddings must be an iterable of 2D arrays") from exc

        embedding_arrays = [
            self._validate_embedding(embedding, f"embeddings[{index}]")
            for index, embedding in enumerate(raw_embeddings)
        ]
        label_array = self._validate_measure_label(labels)
        if embedding_arrays:
            self._configure_metric_workspaces(
                max(embedding.shape[1] for embedding in embedding_arrays),
                max(embedding.dtype.itemsize for embedding in embedding_arrays),
            )
            self._discard_previous_embedding()
        provider_batching, provider_batching_reason = self._provider_batching_mode(
            embedding_arrays
        )
        parallel_fallback_reason = self._parallel_fallback_reason()
        if (
            self._provider.supports_embedding_batching
            and self.execution.embedding_workers > 1
            and not provider_batching
        ):
            parallel_fallback_reason = provider_batching_reason
        batch_plan = build_batch_execution_plan(
            self._execution_plan,
            embedding_count=len(embedding_arrays),
            requested_workers=self.execution.embedding_workers,
            parallel_fallback_reason=parallel_fallback_reason,
            provider_batching=provider_batching,
            provider_batch_input_bytes=(
                embedding_arrays[0].size * np.dtype(self._provider.dtype).itemsize
                if provider_batching
                else 0
            ),
        )
        snc_effective_workers = self._snc_workers_for_collection(
            batch_plan.effective_workers
        )
        self.last_run_info = None
        batch_started = perf_counter()
        results = []
        run_infos = []
        final_cache = self._resource_cache
        if batch_plan.provider_batching:
            results, run_infos, final_cache = self._execute_provider_batches(
                embedding_arrays,
                label_array,
                batch_plan,
                snc_effective_workers,
            )
        elif batch_plan.effective_workers <= 1:
            for index, embedding in enumerate(embedding_arrays):
                try:
                    result, run_info = self._execute_embedding(
                        embedding,
                        label_array,
                        self._resource_cache,
                        snc_effective_workers,
                    )
                except Exception as exc:
                    raise EmbeddingExecutionError(index) from exc
                results.append(result)
                run_infos.append(run_info)
        else:
            results, run_infos, final_cache = self._execute_embedding_batches(
                embedding_arrays,
                label_array,
                batch_plan,
                snc_effective_workers,
            )

        if embedding_arrays:
            self._adopt_execution_state(
                embedding_arrays[-1],
                label_array,
                final_cache,
            )

        self.last_run_info = build_many_run_info(
            plan=self._execution_plan,
            cache=self._resource_cache,
            backend=self._provider.name,
            device=self._provider.device,
            dtype=self._provider.dtype,
            batch_plan=batch_plan,
            run_infos=run_infos,
            total_seconds=perf_counter() - batch_started,
            snc_effective_workers=snc_effective_workers,
        )
        return results

    def iter_measure_many(self, embeddings, labels=None) -> Iterator[EmbeddingResult]:
        """Lazily yield bounded, ordered results for a projection iterable.

        Each yielded :class:`EmbeddingResult` contains the input index, the
        exact value returned by the corresponding ``measure_many()`` item, and
        that projection's diagnostics. At most the planned worker width is
        consumed or evaluated concurrently. Exhaust or close the iterator to
        finalize ``last_run_info`` and release pending execution resources.

        Optional providers that require native tensor batching execute this
        streaming surface sequentially; their materialized ``measure_many()``
        path retains provider-native batching.
        """

        if isinstance(embeddings, (str, bytes)):
            raise TypeError("embeddings must be an iterable of 2D arrays")
        if isinstance(embeddings, np.ndarray) and embeddings.ndim == 2:
            raise ValueError(
                "embeddings must contain multiple 2D arrays; "
                "use measure() for one embedding"
            )
        try:
            embedding_iterator = iter(embeddings)
        except TypeError as exc:
            raise TypeError("embeddings must be an iterable of 2D arrays") from exc

        label_array = self._validate_measure_label(labels)
        self.last_run_info = None
        return self._iter_measure_many(embedding_iterator, label_array)

    def _iter_measure_many(self, embedding_iterator, label_array):
        requested_workers = self.execution.embedding_workers
        fallback_reason = self._parallel_fallback_reason()
        if self._provider.supports_embedding_batching and requested_workers > 1:
            fallback_reason = "streaming_provider_sequential"
        has_workspace = any(definition.workspace for definition in self._definitions)
        if has_workspace:
            # Projection dimensions are unknown until the next lazy input.
            # Plan its scratch before starting it, without speculative workers.
            fallback_reason = "streaming_metric_workspace"
        largest_dimension = 0
        largest_itemsize = 8
        batch_plan = build_batch_execution_plan(
            self._execution_plan,
            embedding_count=requested_workers,
            requested_workers=requested_workers,
            parallel_fallback_reason=fallback_reason,
        )
        snc_effective_workers = self._snc_workers_for_collection(
            batch_plan.effective_workers
        )
        batch_started = perf_counter()
        final_cache = self._resource_cache
        final_embedding = None
        consumed_count = 0
        completed_count = 0
        max_in_flight = 0
        resource_seconds = 0.0
        metric_seconds = 0.0
        metric_timings = [0.0 for _ in self._execution_plan.metric_plans]
        provider_timings: dict[str, float] = {}
        original_resources_reused = True
        stream_complete = False
        failed = True

        def read_next():
            nonlocal consumed_count
            nonlocal largest_dimension, largest_itemsize
            index = consumed_count
            try:
                raw_embedding = next(embedding_iterator)
            except StopIteration:
                return None
            consumed_count += 1
            embedding = self._validate_embedding(
                raw_embedding,
                f"embeddings[{index}]",
            )
            if consumed_count == 1:
                self._discard_previous_embedding()
            if has_workspace:
                largest_dimension = max(largest_dimension, embedding.shape[1])
                largest_itemsize = max(largest_itemsize, embedding.dtype.itemsize)
                self._configure_metric_workspaces(largest_dimension, largest_itemsize)
            return index, embedding

        def observe(index, result, run_info):
            nonlocal completed_count
            nonlocal metric_seconds
            nonlocal original_resources_reused
            nonlocal resource_seconds

            completed_count += 1
            resource_seconds += run_info["resource_seconds"]
            metric_seconds += run_info["metric_seconds"]
            for metric_index, metric in enumerate(run_info["metrics"]):
                metric_timings[metric_index] += metric["seconds"]
            for name, seconds in run_info["provider_timings"].items():
                provider_timings[name] = provider_timings.get(name, 0.0) + seconds
            original_resources_reused = original_resources_reused and all(
                resource["reused"]
                for resource in run_info["resources"]
                if resource["space"] == "orig"
            )
            indexed_info = {"embedding_index": index, **run_info}
            return EmbeddingResult(index=index, result=result, run_info=indexed_info)

        try:
            if batch_plan.effective_workers <= 1:
                while True:
                    item = read_next()
                    if item is None:
                        break
                    index, embedding = item
                    max_in_flight = max(max_in_flight, 1)
                    try:
                        result, run_info = self._execute_embedding(
                            embedding,
                            label_array,
                            self._resource_cache,
                            snc_effective_workers,
                        )
                    except Exception as exc:
                        raise EmbeddingExecutionError(index) from exc
                    final_cache = self._resource_cache
                    final_embedding = embedding
                    yield observe(index, result, run_info)
            else:
                label_view = _readonly_view(label_array)
                base_cache = self._resource_cache
                base_cache.freeze_original()
                pending = deque()
                with ThreadPoolExecutor(
                    max_workers=batch_plan.effective_workers,
                    thread_name_prefix="zadu-embedding",
                ) as executor:

                    def submit_one(retired_cache=None):
                        item = read_next()
                        if item is None:
                            return False
                        # Keep the last yielded cache for early close/exhaustion,
                        # but retire it before refilling the execution window.
                        if retired_cache is not None:
                            retired_cache.begin_run()
                        index, embedding = item
                        future = executor.submit(
                            self._execute_isolated_embedding,
                            _readonly_view(embedding),
                            label_view,
                            base_cache,
                            snc_effective_workers,
                        )
                        pending.append((index, embedding, future))
                        return True

                    while len(pending) < batch_plan.effective_workers and submit_one():
                        pass
                    max_in_flight = max(max_in_flight, len(pending))
                    try:
                        while pending:
                            index, embedding, future = pending.popleft()
                            try:
                                result, run_info, cache = future.result()
                            except Exception as exc:
                                raise EmbeddingExecutionError(index) from exc
                            final_cache = cache
                            final_embedding = embedding
                            yield observe(index, result, run_info)
                            submit_one(final_cache)
                            max_in_flight = max(max_in_flight, len(pending))
                    finally:
                        for _, _, future in pending:
                            future.cancel()
                        pending.clear()
            stream_complete = True
            failed = False
        except GeneratorExit:
            failed = False
            raise
        finally:
            close_input = getattr(embedding_iterator, "close", None)
            if close_input is not None:
                close_input()
            if not failed:
                if final_embedding is not None:
                    self._adopt_execution_state(
                        final_embedding,
                        label_array,
                        final_cache,
                    )
                actual_plan = build_batch_execution_plan(
                    self._execution_plan,
                    embedding_count=consumed_count,
                    requested_workers=requested_workers,
                    parallel_fallback_reason=fallback_reason,
                )
                self.last_run_info = build_stream_run_info(
                    plan=self._execution_plan,
                    cache=self._resource_cache,
                    backend=self._provider.name,
                    device=self._provider.device,
                    dtype=self._provider.dtype,
                    batch_plan=actual_plan,
                    embedding_count=completed_count,
                    input_consumed_count=consumed_count,
                    resource_seconds=resource_seconds,
                    metric_seconds=metric_seconds,
                    provider_timings=provider_timings,
                    metric_timings=metric_timings,
                    total_seconds=perf_counter() - batch_started,
                    original_resources_reused=(
                        original_resources_reused if completed_count else False
                    ),
                    max_in_flight_observed=max_in_flight,
                    stream_complete=stream_complete,
                    snc_effective_workers=snc_effective_workers,
                )

    def _execute_provider_batches(
        self,
        embedding_arrays,
        label_array,
        batch_plan: BatchExecutionPlan,
        snc_effective_workers: dict[int, int] | None,
    ):
        """Build projection-space resources in native batches, then score in order."""

        results = []
        run_infos = []
        final_cache = self._resource_cache
        batch_size = batch_plan.native_batch_size
        for batch_start in range(0, len(embedding_arrays), batch_size):
            batch = embedding_arrays[batch_start : batch_start + batch_size]
            preparation_started = perf_counter()
            try:
                caches = final_cache.prepare_embedded_batch(batch)
            except Exception as exc:
                failed_index = batch_start + getattr(exc, "batch_index", 0)
                raise EmbeddingExecutionError(failed_index) from exc
            preparation_seconds = (perf_counter() - preparation_started) / len(batch)
            for offset, (embedding, cache) in enumerate(
                zip(batch, caches, strict=True)
            ):
                embedding_index = batch_start + offset
                try:
                    result, run_info = self._execute_prepared_embedding(
                        embedding,
                        label_array,
                        cache,
                        snc_effective_workers,
                        preparation_seconds=preparation_seconds,
                    )
                except Exception as exc:
                    raise EmbeddingExecutionError(embedding_index) from exc
                results.append(result)
                run_infos.append(run_info)
                final_cache = cache
            if batch_start + len(batch) < len(embedding_arrays):
                # All native batch resources have been scored. Drop their
                # arrays, including the runner's initial cache, before building
                # the next batch (assignment alone retains the old RHS inputs).
                for cache in caches:
                    cache.begin_run()
                del caches
        return results, run_infos, final_cache

    def _execute_embedding_batches(
        self,
        embedding_arrays,
        label_array,
        batch_plan: BatchExecutionPlan,
        snc_effective_workers: dict[int, int] | None,
    ):
        """Run worker-sized batches so completed caches cannot accumulate."""

        results = []
        run_infos = []
        final_cache = self._resource_cache
        label_view = _readonly_view(label_array)
        base_cache = self._resource_cache
        base_cache.freeze_original()
        worker_count = batch_plan.effective_workers
        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="zadu-embedding",
        ) as executor:
            for batch_start in range(0, len(embedding_arrays), worker_count):
                batch = embedding_arrays[batch_start : batch_start + worker_count]
                futures = [
                    executor.submit(
                        self._execute_isolated_embedding,
                        _readonly_view(embedding),
                        label_view,
                        base_cache,
                        snc_effective_workers,
                    )
                    for embedding in batch
                ]
                for offset, future in enumerate(futures):
                    embedding_index = batch_start + offset
                    try:
                        result, run_info, cache = future.result()
                    except Exception as exc:
                        for pending in futures[offset + 1 :]:
                            pending.cancel()
                        raise EmbeddingExecutionError(embedding_index) from exc
                    results.append(result)
                    run_infos.append(run_info)
                    if embedding_index == len(embedding_arrays) - 1:
                        final_cache = cache
                    else:
                        # Futures retain their results until they are dropped;
                        # release completed projection resources explicitly.
                        cache.begin_run()
                del futures
        return results, run_infos, final_cache

    def _execute_isolated_embedding(
        self,
        embedding,
        label,
        base_cache: ResourceCache,
        snc_effective_workers: dict[int, int] | None,
    ):
        cache = base_cache.fork_original(base_cache.provider.fork())
        result, run_info = self._execute_embedding(
            embedding,
            label,
            cache,
            snc_effective_workers,
        )
        return result, run_info, cache

    def _validate_embedding(self, emb, name: str) -> np.ndarray:
        emb_array = as_finite_2d(emb, name)
        if self.orig.shape[0] != emb_array.shape[0]:
            raise ValueError(
                f"orig and {name} must have the same number of rows "
                f"(orig={self.orig.shape[0]}, emb={emb_array.shape[0]})"
            )
        return emb_array

    def _discard_previous_embedding(self) -> None:
        """Release old compatibility views before the next allocation phase."""
        self.emb_distance_matrix = None
        self.emb_knn_ranking = None
        self.emb_knn_indices = None
        self.emb = None
        self._resource_cache.begin_run()

    def _configure_metric_workspaces(self, dimension: int, itemsize: int) -> None:
        """Finalize scratch estimates once projection shapes are known."""
        base = self._resource_execution_plan
        available = (
            None
            if self.max_memory_bytes is None
            else self.max_memory_bytes - base.estimated_cache_bytes
        )
        estimates = {}
        for index, metric in enumerate(self._metrics):
            definition = metric.definition
            width = max(8, itemsize, self.orig.dtype.itemsize)
            if definition.workspace == "procrustes":
                workspace = procrustes_workspace(
                    len(self.orig),
                    self.orig.shape[1],
                    dimension,
                    metric.params["k"],
                    width,
                )
            elif definition.workspace == "gap":
                workspace = gap_workspace(
                    len(self.orig),
                    self.orig.shape[1],
                    dimension,
                    width,
                    precomputed=metric.params.get("metric") == "precomputed",
                )
            else:
                continue
            try:
                estimates[index] = workspace.plan(available)
            except MemoryError as exc:
                raise MemoryError(f"{definition.id}: {exc}") from exc
        peak = max(
            base.planned_peak_bytes,
            base.estimated_cache_bytes + max(estimates.values(), default=0),
        )
        self._execution_plan = replace(
            base,
            metric_working_bytes=estimates,
            planned_peak_bytes=peak,
            per_embedding_peak_bytes=peak - base.original_cache_bytes,
        )
        self._resource_cache.plan = self._execution_plan

    def _validate_measure_label(self, label):
        if not any(definition.needs_label for definition in self._definitions):
            return label
        if label is None:
            names = [
                definition.id
                for definition in self._definitions
                if definition.needs_label
            ]
            raise ValueError(f"Label is required for measure(s): {', '.join(names)}")
        minimum = 2 if any(d.alias == "ca_tnc" for d in self._definitions) else 1
        return validate_labels(label, self.orig.shape[0], min_classes=minimum)

    def _measure_validated(self, emb_array, label_array):
        """Measure one validated projection and return its result and diagnostics."""

        snc_effective_workers = self._snc_workers_for_collection(1)
        result, run_info = self._execute_embedding(
            emb_array,
            label_array,
            self._resource_cache,
            snc_effective_workers,
        )
        self._adopt_execution_state(emb_array, label_array, self._resource_cache)
        return result, run_info

    def _execute_embedding(
        self,
        emb_array,
        label_array,
        cache: ResourceCache,
        snc_effective_workers: dict[int, int] | None,
    ):
        """Execute one projection without mutating collection-level state."""

        preparation_started = perf_counter()
        cache.begin_run()
        cache.prepare_embedded(emb_array)
        return self._execute_prepared_embedding(
            emb_array,
            label_array,
            cache,
            snc_effective_workers,
            preparation_seconds=perf_counter() - preparation_started,
        )

    def _execute_prepared_embedding(
        self,
        emb_array,
        label_array,
        cache: ResourceCache,
        snc_effective_workers: dict[int, int] | None,
        *,
        preparation_seconds: float = 0.0,
    ):
        """Finish paired resources and metrics after projection preparation."""

        run_started = perf_counter()

        score_results = []
        local_results = []
        metric_timings = []
        partitions = {}
        metric_info = {}
        for index, metric in enumerate(self._metrics):
            definition = metric.definition
            cache.prepare_paired(self.orig, emb_array, index, labels=label_array)
            exec_params = dict(metric.params)
            if "orig" in definition.inputs:
                exec_params["orig"] = self.orig
            if "emb" in definition.inputs:
                exec_params["emb"] = emb_array
            if definition.needs_label:
                exec_params["label"] = label_array
            exec_params.update(
                cache.arguments_for(self._execution_plan.metric_plans[index])
            )
            if index in self._execution_plan.metric_working_bytes:
                exec_params["working_memory_bytes"] = (
                    self._execution_plan.metric_working_bytes[index]
                )
            snc_plan = self._execution_plan.snc_plan
            if snc_plan is not None and index in snc_plan.effective_workers:
                workers = snc_effective_workers[index]
                exec_params["n_jobs"] = workers
                exec_params["working_memory_bytes"] = (
                    snc_plan.graph_bytes[index]
                    + workers * snc_plan.iteration_bytes[index]
                )
            if definition.supports_local:
                exec_params["return_local"] = self.return_local

            if self.verbose:
                print(f"Computing {definition.id}")
            metric_started = perf_counter()
            if definition.alias == "c_evm":
                result, info = definition.load().evaluate(
                    **exec_params, cache=partitions
                )
                metric_info[index] = {"partition": info}
            elif definition.alias == "l_tnc":
                result, info = definition.load().evaluate(
                    **exec_params, cache=self._label_pairs
                )
                metric_info[index] = {"l_tnc": info}
            elif definition.alias == "kl_div" or (
                definition.alias == "dtm" and metric.params["method"] == "chazal"
            ):
                result, info = definition.load().measure(
                    **exec_params, return_info=True
                )
                metric_info[index] = {definition.alias: info}
            elif definition.alias == "snc":
                result, info = definition.load().measure(
                    **exec_params, return_info=True
                )
                metric_info[index] = {"directions": info}
            else:
                result = definition.load().measure(**exec_params)
            metric_timings.append((definition.id, perf_counter() - metric_started))
            if self.return_local and definition.supports_local:
                score, local = result
                score_results.append(_python_scalars(score))
                local_results.append(local)
            else:
                score_results.append(_python_scalars(result))
                if self.return_local:
                    local_results.append(None)
            cache.release_after(index)

        run_info = build_run_info(
            plan=self._execution_plan,
            cache=cache,
            backend=cache.provider.name,
            device=cache.provider.device,
            dtype=cache.provider.dtype,
            metric_timings=metric_timings,
            total_seconds=preparation_seconds + perf_counter() - run_started,
            snc_effective_workers=snc_effective_workers,
        )
        for index, info in metric_info.items():
            run_info["metrics"][index].update(info)
        if self.return_local:
            return (score_results, local_results), run_info
        return score_results, run_info

    def _provider_batching_mode(
        self,
        embedding_arrays: list[np.ndarray],
    ) -> tuple[bool, str | None]:
        """Select native batching without enabling unsafe provider threads."""

        if not self._provider.supports_embedding_batching:
            return False, None
        if self.execution.embedding_workers <= 1:
            return False, None
        if len(embedding_arrays) <= 1:
            return False, "embedding_count"
        dimensions = {embedding.shape[1] for embedding in embedding_arrays}
        if len(dimensions) != 1:
            return False, "embedding_shape_mismatch"
        if not any(
            self._provider.can_batch(key)
            for key in self._execution_plan.resources_for(Space.EMBEDDED)
        ):
            return False, "no_batchable_embedded_resources"
        return True, None

    def _snc_workers_for_collection(
        self,
        collection_workers: int,
    ) -> dict[int, int] | None:
        snc_plan = self._execution_plan.snc_plan
        if snc_plan is None:
            return None
        if collection_workers > 1:
            return {index: 1 for index in snc_plan.effective_workers}
        return dict(snc_plan.effective_workers)

    def _parallel_fallback_reason(self) -> str | None:
        for metric in self._metrics:
            definition = metric.definition
            params = dict(metric.params)
            if _contains_mutable_random_state(params):
                return "mutable_random_state"
            if (
                definition.id == "steadiness_cohesiveness"
                and params.get("random_state") is None
            ):
                return "unseeded_snc"
            if definition.id == "clustering_and_external_validation_measure":
                clustering = str(params.get("clustering", "kmeans")).lower()
                clustering_args = params.get("clustering_args")
                if (
                    clustering == "kmeans"
                    and isinstance(clustering_args, dict)
                    and clustering_args.get("random_state", 0) is None
                ):
                    return "unseeded_kmeans"
        return None

    def _adopt_execution_state(
        self,
        emb_array,
        label_array,
        cache: ResourceCache,
    ) -> None:
        self.emb = emb_array
        self.label = label_array
        self._resource_cache = cache
        self._provider = cache.provider
        self._sync_resource_views()

    @staticmethod
    def _resolve_execution(
        execution: ExecutionConfig | None,
        max_memory_bytes: int | None,
    ) -> ExecutionConfig:
        if execution is not None and not isinstance(execution, ExecutionConfig):
            raise TypeError("execution must be an ExecutionConfig")
        config = execution or ExecutionConfig()
        if max_memory_bytes is None:
            return config
        if isinstance(max_memory_bytes, bool) or not isinstance(
            max_memory_bytes, Integral
        ):
            raise TypeError("max_memory_bytes must be an integer")
        if max_memory_bytes < 1:
            raise ValueError("max_memory_bytes must be greater than zero")
        if config.memory_budget_bytes is not None:
            raise ValueError(
                "Provide only one of max_memory_bytes or execution.memory_budget"
            )
        return replace(config, memory_budget=int(max_memory_bytes))

    def _sync_plan_views(self) -> None:
        for metric in self._execution_plan.metric_plans:
            for binding in metric.bindings:
                k = binding.requests[0].k
                if k is None:
                    continue
                argument = binding.requirement.argument
                if argument in {"knn_ranking_info", "rank_comparisons"}:
                    self.ranking_k = max(self.ranking_k, k)
                elif argument == "knn_info" and binding.requirement.spaces == (
                    Space.ORIGINAL,
                ):
                    self.knn_orig_k = max(self.knn_orig_k, k)
                elif argument in {"knn_info", "neighbor_statistics"}:
                    self.knn_both_k = max(self.knn_both_k, k)
                elif argument == "knn_emb_info":
                    self.knn_emb_k = max(self.knn_emb_k, k)

    def _prepare_original_space(self) -> None:
        self._resource_cache.prepare_original(self.orig)
        self._sync_resource_views()

    def _estimate_cache_bytes(self) -> int:
        """Estimate persistent original and projection cache storage."""

        return self._execution_plan.estimated_cache_bytes

    def _prepare_embedded_space(self) -> None:
        self._resource_cache.prepare_embedded(self.emb)
        self._sync_resource_views()

    def _prepare_paired_resources(self) -> None:
        self._resource_cache.prepare_paired(self.orig, self.emb, labels=self.label)

    def _sync_resource_views(self) -> None:
        self.orig_distance_matrix = self._resource_cache.distance_matrix(Space.ORIGINAL)
        self.emb_distance_matrix = self._resource_cache.distance_matrix(Space.EMBEDDED)
        self.orig_knn_indices = self._resource_cache.neighbor_indices(Space.ORIGINAL)
        self.emb_knn_indices = self._resource_cache.neighbor_indices(Space.EMBEDDED)
        self.orig_knn_ranking = self._resource_cache.ranking(Space.ORIGINAL)
        self.emb_knn_ranking = self._resource_cache.ranking(Space.EMBEDDED)

    @staticmethod
    def _geodesic_distance(phi1, lambda1, phi2, lambda2) -> float:
        return NumpyResourceProvider.geodesic_distance(phi1, lambda1, phi2, lambda2)

    @classmethod
    def _pairwise_geodesic_distance_matrix(cls, orig):
        return NumpyResourceProvider.pairwise_geodesic_distance_matrix(orig)


def _python_scalars(value):
    """Convert NumPy scalar results while preserving arrays used by local output."""

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _python_scalars(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_python_scalars(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_python_scalars(item) for item in value)
    return value


def _readonly_view(value):
    if value is None:
        return None
    view = np.asarray(value).view()
    view.flags.writeable = False
    return view


def _contains_mutable_random_state(value) -> bool:
    if isinstance(value, (np.random.Generator, np.random.RandomState)):
        return True
    if isinstance(value, dict):
        return any(_contains_mutable_random_state(item) for item in value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_mutable_random_state(item) for item in value)
    return False
