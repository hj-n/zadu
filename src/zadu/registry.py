"""Explicit registry describing every metric exposed by :class:`zadu.ZADU`."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from types import ModuleType
from typing import Any

from .engine.resources import (
    CHAZAL_PROFILES,
    CONDITIONAL_PROBABILITIES,
    DENSITIES,
    EXPECTED_CA_TNC,
    EXPECTED_TNC,
    KL_OUTPUT,
    KNN_EMB_INFO,
    KNN_ORIG_INFO,
    NEIGHBOR_STATISTICS,
    ORDERED_PAIR_STATISTICS,
    PAIR_STATISTICS,
    RANK_COMPARISONS,
    SNC_KNN_INFO,
    TOPOGRAPHIC_KNN_INFO,
    TOPOGRAPHIC_PRODUCT_STATISTICS,
    ResourceRequirement,
)

RequirementSelector = Callable[[Mapping[str, Any]], tuple[ResourceRequirement, ...]]


@dataclass(frozen=True)
class MetricDefinition:
    """Execution contract for one metric."""

    id: str
    alias: str
    inputs: frozenset[str] = frozenset(("orig", "emb"))
    user_params: frozenset[str] = frozenset()
    needs_label: bool = False
    resources: tuple[ResourceRequirement, ...] = ()
    supports_local: bool = False
    k_rule: str | None = None
    workspace: str | None = None

    select_resources: RequirementSelector | None = None

    def requirements(
        self, params: Mapping[str, Any]
    ) -> tuple[ResourceRequirement, ...]:
        return (
            self.resources
            if self.select_resources is None
            else self.select_resources(params)
        )

    def load(self) -> ModuleType:
        return import_module(f"zadu.measures.{self.id}")

    @property
    def cache(self) -> frozenset[str]:
        """Backward-compatible view of injected resource argument names."""

        return frozenset(requirement.argument for requirement in self.resources)


def _metric(
    id: str,
    alias: str,
    *,
    params: tuple[str, ...] = (),
    inputs: tuple[str, ...] = ("orig", "emb"),
    label: bool = False,
    resources: tuple[ResourceRequirement, ...] = (),
    local: bool = False,
    k_rule: str | None = None,
    workspace: str | None = None,
    select_resources: RequirementSelector | None = None,
) -> MetricDefinition:
    return MetricDefinition(
        id=id,
        alias=alias,
        inputs=frozenset(inputs),
        user_params=frozenset(params),
        needs_label=label,
        resources=resources,
        supports_local=local,
        k_rule=k_rule,
        workspace=workspace,
        select_resources=select_resources,
    )


METRICS = (
    _metric(
        "trustworthiness_continuity",
        "tnc",
        params=("k", "tie_method"),
        resources=(EXPECTED_TNC, RANK_COMPARISONS),
        select_resources=lambda params: (
            (EXPECTED_TNC,)
            if params["tie_method"] == "expected"
            else (RANK_COMPARISONS,)
        ),
        local=True,
        k_rule="tnc",
    ),
    _metric(
        "mean_relative_rank_error",
        "mrre",
        params=("k", "tie_method", "normalization"),
        resources=(RANK_COMPARISONS,),
        local=True,
        k_rule="neighbor",
    ),
    _metric(
        "local_continuity_meta_criteria",
        "lcmc",
        params=("k", "tie_method"),
        resources=(NEIGHBOR_STATISTICS,),
        local=True,
        k_rule="neighbor",
    ),
    _metric(
        "neighborhood_hit",
        "nh",
        params=("k", "tie_method"),
        inputs=("emb",),
        label=True,
        resources=(KNN_EMB_INFO,),
        local=True,
        k_rule="neighbor",
    ),
    _metric(
        "class_aware_trustworthiness_continuity",
        "ca_tnc",
        params=("k", "tie_method"),
        label=True,
        resources=(EXPECTED_CA_TNC, RANK_COMPARISONS),
        select_resources=lambda params: (
            (EXPECTED_CA_TNC,)
            if params["tie_method"] == "expected"
            else (RANK_COMPARISONS,)
        ),
        local=True,
        k_rule="tnc",
    ),
    _metric(
        "label_trustworthiness_and_continuity",
        "l_tnc",
        params=("cvm", "tie_method", "dsc_scale"),
        label=True,
    ),
    _metric(
        "neighbor_dissimilarity",
        "nd",
        params=("k", "graph_mode", "tie_method"),
        resources=(NEIGHBOR_STATISTICS,),
        k_rule="neighbor",
    ),
    _metric(
        "distance_to_measure",
        "dtm",
        params=("sigma", "method", "mass"),
        resources=(DENSITIES, CHAZAL_PROFILES),
        select_resources=lambda params: (
            (DENSITIES,) if params["method"] == "topoae" else (CHAZAL_PROFILES,)
        ),
    ),
    _metric(
        "kl_divergence",
        "kl_div",
        params=("sigma", "method", "perplexity", "scale"),
        resources=(DENSITIES, CONDITIONAL_PROBABILITIES, KL_OUTPUT),
        select_resources=lambda params: (
            (DENSITIES,)
            if params["method"] == "density"
            else (CONDITIONAL_PROBABILITIES, KL_OUTPUT)
        ),
    ),
    _metric(
        "distance_consistency",
        "dsc",
        inputs=("emb",),
        label=True,
        params=("tie_method",),
    ),
    _metric("pearson_r", "pr", resources=(PAIR_STATISTICS,)),
    _metric("spearman_rho", "srho", resources=(ORDERED_PAIR_STATISTICS,)),
    _metric(
        "internal_validation_measure",
        "ivm",
        params=("measure", "p", "q"),
        inputs=("emb",),
        label=True,
    ),
    _metric(
        "clustering_and_external_validation_measure",
        "c_evm",
        params=(
            "measure",
            "clustering",
            "clustering_args",
            "noise_policy",
            "average_method",
            "beta",
        ),
        inputs=("emb",),
        label=True,
    ),
    _metric(
        "steadiness_cohesiveness",
        "snc",
        params=(
            "iteration",
            "mode",
            "tie_method",
            "walk_num_ratio",
            "alpha",
            "k",
            "clustering_strategy",
            "random_state",
            "n_jobs",
        ),
        resources=(SNC_KNN_INFO,),
        local=True,
        k_rule="optional_neighbor",
    ),
    _metric(
        "topographic_product",
        "topo",
        params=("k", "ties"),
        resources=(TOPOGRAPHIC_KNN_INFO, TOPOGRAPHIC_PRODUCT_STATISTICS),
        k_rule="full_neighbor",
    ),
    _metric(
        "procrustes",
        "proc",
        params=("k", "tie_method"),
        resources=(KNN_ORIG_INFO,),
        k_rule="procrustes",
        workspace="procrustes",
    ),
    _metric("stress", "stress", resources=(PAIR_STATISTICS,)),
    _metric(
        "scale_normalized_stress",
        "sn_stress",
        resources=(PAIR_STATISTICS,),
    ),
    _metric(
        "non_metric_stress",
        "nm_stress",
        params=("ties",),
        resources=(ORDERED_PAIR_STATISTICS,),
    ),
    _metric(
        "class_angular_distortion_index",
        "cadi",
        params=("n_triplets", "random_seed", "sampling", "scale"),
        label=True,
    ),
    _metric("gap_index", "gi", params=("metric", "denominator_floor"), workspace="gap"),
)

METRIC_BY_ID = {metric.id: metric for metric in METRICS}
METRIC_BY_ALIAS = {metric.alias: metric for metric in METRICS}
METRIC_LOOKUP = {**METRIC_BY_ID, **METRIC_BY_ALIAS}
