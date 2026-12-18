"""Normalize public specifications before allocating any resources."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from inspect import signature
from types import MappingProxyType
from typing import Any

from ..measures.utils.validation import (
    positive_count,
    resolve_neighbor_k,
    resolve_triplets,
    validate_dsc_tie_method,
    validate_index_tie_method,
    validate_mrre_options,
    validate_nd_options,
    validate_nm_ties,
    validate_positive_real,
    validate_snc_options,
    validate_snc_strategy,
    validate_tnc_tie_method,
    validate_topo_ties,
)
from ..registry import METRIC_LOOKUP, MetricDefinition
from .resources import ResourceRequirement


@dataclass(frozen=True, slots=True)
class ResolvedMetric:
    definition: MetricDefinition
    params: Mapping[str, Any]
    supplied: frozenset[str]
    requirements: tuple[ResourceRequirement, ...]

    def __reduce__(self):
        # Resource selectors live in the registry. Serialize only the selected
        # requirements and concrete arguments, including any advanced RNGs.
        return _restore_metric, (
            self.definition.id,
            dict(self.params),
            self.supplied,
            self.requirements,
        )


def _restore_metric(metric_id, params, supplied, requirements):
    return ResolvedMetric(
        METRIC_LOOKUP[metric_id], MappingProxyType(params), supplied, requirements
    )


def resolve_metric(spec: dict, n_samples: int) -> ResolvedMetric:
    """Keep omission distinct from explicit None until the metric interprets it."""
    if not isinstance(spec, dict):
        raise TypeError("Each measure specification must be a dictionary")
    if "id" not in spec:
        raise ValueError(f"Measure specification missing required key 'id': {spec}")
    raw_id = spec["id"]
    name = str(getattr(raw_id, "value", raw_id))
    definition = METRIC_LOOKUP.get(name)
    if definition is None:
        raise ValueError(f"Invalid measure name: {name}")
    supplied = spec.get("params")
    if supplied is None:
        supplied = {}
    if not isinstance(supplied, dict):
        raise TypeError(f"Invalid params for measure {name}: params must be a dict")
    unknown = set(supplied) - definition.user_params
    if unknown:
        names = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"Invalid parameter(s) {names} for measure {definition.id}")

    # Read defaults only from the selected standalone function. Keep the
    # explicitly supplied keys for conditional validation and diagnostics.
    module = definition.load()
    parameters = signature(module.measure).parameters
    params = {
        key: supplied.get(key, p.default)
        for key, p in parameters.items()
        if key in definition.user_params
    }
    if definition.k_rule:
        params["k"] = resolve_neighbor_k(n_samples, params["k"], definition.k_rule)
    if definition.alias == "srho" and n_samples < 3:
        raise ValueError("Spearman correlation requires at least 3 samples")
    if definition.alias == "pr" and n_samples < 3:
        raise ValueError("Pearson correlation requires at least 3 samples")
    if definition.alias in {"tnc", "ca_tnc"}:
        validate_tnc_tie_method(params["tie_method"])
    if definition.alias in {"lcmc", "nh", "proc"}:
        validate_index_tie_method(params["tie_method"], definition.alias.upper())
    if definition.alias == "dsc":
        validate_dsc_tie_method(params["tie_method"])
    if definition.alias == "topo":
        validate_topo_ties(params["ties"])
    if definition.alias == "nm_stress":
        validate_nm_ties(params["ties"])
    if definition.alias == "nd":
        validate_nd_options(params["graph_mode"], params["tie_method"])
    if definition.alias == "mrre":
        validate_mrre_options(params["tie_method"], params["normalization"])
    if definition.alias in {"dtm", "kl_div", "gi"}:
        params = module.resolve_options(n_samples, **params)
    elif "sigma" in params:
        params["sigma"] = validate_positive_real(params["sigma"], "sigma")
    if definition.alias == "snc":
        validate_snc_options(params["k"], params["mode"], params["tie_method"])
        params["clustering_strategy"] = validate_snc_strategy(
            params["clustering_strategy"]
        )
        for key in ("iteration", "n_jobs"):
            params[key] = positive_count(params[key], key)
        for key in ("walk_num_ratio", "alpha"):
            params[key] = validate_positive_real(params[key], key)
    if definition.alias == "cadi":
        params["n_triplets"] = resolve_triplets(
            n_samples,
            params["n_triplets"],
            params["sampling"],
            params["scale"],
            params["random_seed"],
        )
    if definition.alias in {"ivm", "l_tnc", "c_evm"}:
        params = module.resolve_options(**params)
    effective = MappingProxyType(params)
    return ResolvedMetric(
        definition, effective, frozenset(supplied), definition.requirements(effective)
    )


def resolve_specs(specs: Sequence[dict], n_samples: int) -> tuple[ResolvedMetric, ...]:
    if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence):
        raise TypeError("spec_list must be a sequence of measure specifications")
    return tuple(resolve_metric(spec, n_samples) for spec in deepcopy(specs))
