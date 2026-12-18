import numpy as np
import numpy.typing as npt

from .utils.snc_cpu import SNCCPU
from .utils.validation import validate_pair


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    iteration: int = 150,
    walk_num_ratio: float = 0.3,
    alpha: float = 0.1,
    k: int | None = None,
    clustering_strategy: str = "hdbscan",
    knn_info: tuple | None = None,
    return_local: bool = False,
    random_state: int | np.random.Generator | None = None,
    n_jobs: int = 1,
    working_memory_bytes: int | None = None,
    *,
    mode: str = "theoretical",
    tie_method: str = "index",
    return_info: bool = False,
) -> tuple | dict:
    """Score sampled cluster comparisons in both directions.

    Choose theoretical, paper or legacy normalization. A direction with no
    comparisons is NaN outside legacy mode. Request return_info for pair
    weights and reasons, plus strengths and counts when return_local is set.
    """
    orig, emb = validate_pair(orig, emb)
    snc_obj = SNCCPU(
        orig,
        emb,
        iteration=iteration,
        walk_num_ratio=walk_num_ratio,
        alpha=alpha,
        k=k,
        cluster_strategy=clustering_strategy,
        random_state=random_state,
        n_jobs=n_jobs,
        working_memory_bytes=working_memory_bytes,
        mode=mode,
        tie_method=tie_method,
    )

    snc_obj.fit(record_vis_info=return_local, knn_info=knn_info)

    steadiness = snc_obj.steadiness()
    cohesiveness = snc_obj.cohesiveness()

    result = {"steadiness": steadiness, "cohesiveness": cohesiveness}
    if return_local:
        stead_local, cohev_local = snc_obj.local_scores()
        result = (
            result,
            {"local_steadiness": stead_local, "local_cohesiveness": cohev_local},
        )
    return (result, snc_obj.diagnostics()) if return_info else result
