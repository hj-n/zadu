"""Normalize public specifications before allocating any resources."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from inspect import signature
from numbers import Integral
from types import MappingProxyType
from typing import Any

from ..measures.utils.validation import (
    resolve_neighbor_k,
    resolve_triplets,
    validate_positive_real,
)
from ..registry import METRIC_LOOKUP, MetricDefinition
from .resources import ResourceRequirement


@dataclass(frozen=True, slots=True)
class ResolvedMetric:
    definition: MetricDefinition
    params: Mapping[str, Any]
    supplied: frozenset[str]
    requirements: tuple[ResourceRequirement, ...]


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

    # The standalone signature owns public defaults. A conditional resolver can
    # select a subset before inserting defaults, e.g. a method-specific bandwidth.
    parameters = signature(definition.load().measure).parameters
    params = {
        key: supplied.get(key, p.default)
        for key, p in parameters.items()
        if key in definition.user_params
    }
    if definition.k_rule:
        params["k"] = resolve_neighbor_k(n_samples, params["k"], definition.k_rule)
    if "sigma" in params:
        params["sigma"] = validate_positive_real(params["sigma"], "sigma")
    if definition.alias == "snc":
        for key in ("iteration", "n_jobs"):
            value = params[key]
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{key} must be an integer")
            if value < 1:
                raise ValueError(f"{key} must be at least 1")
            params[key] = int(value)
        for key in ("walk_num_ratio", "alpha"):
            params[key] = validate_positive_real(params[key], key)
    if definition.alias == "cadi":
        params["n_triplets"] = resolve_triplets(n_samples, params["n_triplets"])
    for key in ("measure", "clustering", "cvm"):
        if key in params:
            if not isinstance(params[key], str):
                raise TypeError(f"{key} must be a string")
            params[key] = params[key].lower()
    effective = MappingProxyType(params)
    return ResolvedMetric(
        definition, effective, frozenset(supplied), definition.requirements(effective)
    )


def resolve_specs(specs: Sequence[dict], n_samples: int) -> tuple[ResolvedMetric, ...]:
    if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence):
        raise TypeError("spec_list must be a sequence of measure specifications")
    return tuple(resolve_metric(spec, n_samples) for spec in deepcopy(specs))
