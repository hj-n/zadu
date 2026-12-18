"""Independent, small-input calculations. No imports from the ZADU runtime."""

from . import classes, gap, neighbors, pairs, snc


def calculate(alias, data, params, *, events=(), seed=0):
    x, y, labels = data["original"], data["projection"], data.get("labels")
    if alias == "topo":
        return neighbors.topographic(x, y, **params)
    if alias in {"mrre", "lcmc", "nh", "nd", "ca_tnc"}:
        return neighbors.ranks(alias, x, y, labels, **params)
    if alias == "proc":
        return neighbors.procrustes(x, y, **params)
    if alias in {"pr", "srho", "stress", "sn_stress", "nm_stress"}:
        return pairs.pairs(alias, x, y, **params)
    if alias in {"dtm", "kl_div"}:
        return pairs.distributions(alias, x, y, **params)
    if alias == "ivm":
        return classes.internal(y, labels, **params)
    if alias == "dsc":
        strict = params["tie_method"] == "strict"
        return {"distance_consistency": classes.dsc(y, labels, strict=strict)}, {}
    if alias == "l_tnc":
        return classes.label_scores(x, y, labels, **params)
    if alias == "cadi":
        return classes.angular(x, y, labels, **params)
    if alias == "c_evm":
        return classes.external(
            labels,
            data["partition"],
            **{k: v for k, v in params.items() if k != "clustering_args"},
        )
    if alias == "gi":
        faces = gap.empty_circles(y)
        if not faces:
            raise ValueError("This reference needs a general-position planar layout")
        value, _ = gap.reference(
            x, y, faces, denominator_floor=params.get("denominator_floor", 1e-6)
        )
        return {"gap_index": float(value)}, {}
    if alias == "snc":
        if not events:
            raise ValueError("Supply the sampled rows and partitions")
        return snc.replay(
            x,
            y,
            events,
            params["k"],
            params.get("alpha", 0.1),
            params.get("profile", params.get("mode", "theoretical")),
            include_local="profile" not in params,
        )
    raise KeyError(alias)
