from enum import Enum

import numpy as np
import numpy.typing as npt

from ..kernels import dtm
from .utils import pairwise_dist as pdist
from .utils.validation import validate_pair, validate_positive_real


class _Default(Enum):
    OMITTED = "omitted"


_DEFAULT = _Default.OMITTED


def resolve_options(n, method="topoae", sigma=_DEFAULT, mass=_DEFAULT):
    if not isinstance(method, str):
        raise TypeError("DTM method must be a string")
    if method == "topoae":
        if mass is not _DEFAULT:
            raise ValueError("mass is only available for method='chazal'")
        return dict(
            method=method,
            sigma=0.1 if sigma is _DEFAULT else validate_positive_real(sigma, "sigma"),
        )
    if method != "chazal":
        raise ValueError("DTM method must be topoae or chazal")
    if sigma is not _DEFAULT:
        raise ValueError("sigma is only available for method='topoae'")
    if mass is _DEFAULT:
        raise ValueError("method='chazal' requires mass")
    mass = validate_positive_real(mass, "mass")
    if not 1 / n < mass < 1:
        raise ValueError("Chazal DTM requires 1/n < mass < 1")
    return dict(method=method, mass=mass)


def _pair(values, name):
    if (
        not isinstance(values, (list, tuple, np.ndarray))
        or (isinstance(values, np.ndarray) and values.ndim == 0)
        or len(values) != 2
    ):
        raise ValueError(f"{name} must contain original and embedded values")
    return values


def measure(
    orig: npt.NDArray,
    emb: npt.NDArray,
    sigma: float | _Default = _DEFAULT,
    distance_matrices: tuple | None = None,
    densities: tuple | None = None,
    *,
    method: str = "topoae",
    mass: float | _Default = _DEFAULT,
    return_info: bool = False,
    chazal_profiles: tuple | None = None,
) -> dict | tuple:
    """Compare aligned observations with either DTM convention.

    TopoAE returns the L1 difference of density shares (sigma defaults to
    0.1). Chazal requires 1/n < mass < 1 and includes the query observation.
    ZADU averages the absolute difference of diameter-normalized distances.
    Request return_info for the profiles in original and normalized units.

    Moor et al. (2020), Topological Autoencoders, section 5.1.3.
    Chazal et al. (2011), Geometric Inference for Probability Measures,
    definition 3.2.
    """
    orig, emb = validate_pair(orig, emb)
    n = len(orig)
    params = resolve_options(n, method, sigma, mass)
    if sum(v is not None for v in (distance_matrices, densities, chazal_profiles)) > 1:
        raise ValueError("Supply only one pair of DTM caches")
    if any(not np.any(points != points[0]) for points in (orig, emb)):
        raise ValueError("DTM is undefined when all pairwise distances are zero")
    matrices = (None, None)
    if distance_matrices is not None:
        matrices = tuple(
            dtm.validate_distances(a, n)
            for a in _pair(distance_matrices, "distance_matrices")
        )
    info = params.copy()
    if method == "topoae":
        if chazal_profiles is not None:
            raise ValueError("Chazal profiles cannot supply TopoAE densities")
        if densities is None:

            def density(points, matrix):
                if matrix is None:
                    scaled, _, distance = dtm.euclidean(points)
                    matrix = distance(scaled, scaled)
                return pdist.distance_matrix_to_density(matrix, params["sigma"])

            densities = tuple(
                density(p, m) for p, m in zip((orig, emb), matrices, strict=True)
            )
        a, b = (dtm.validate_density(v, n) for v in _pair(densities, "densities"))
        value = dtm.density_l1(a, b)
        if return_info:
            info.update(
                original={"density": a.tolist()}, embedded={"density": b.tolist()}
            )
    else:
        if densities is not None:
            raise ValueError("Chazal DTM cannot be recovered from densities")
        m = params["mass"]
        if chazal_profiles is None:
            chazal_profiles = tuple(
                dtm.profiles(p, [m], matrix=matrix)[m]
                for p, matrix in zip((orig, emb), matrices, strict=True)
            )
        a, b = _pair(chazal_profiles, "chazal_profiles")
        for profile in (a, b):
            if (
                not isinstance(profile, dtm.ChazalProfile)
                or profile.mass != m
                or profile.distances.shape != (n,)
                or not np.isfinite(profile.diameter)
                or profile.diameter <= 0
                or not np.isfinite(profile.distances).all()
                or np.any(profile.distances < 0)
                or np.any(profile.distances > profile.diameter)
            ):
                raise ValueError("Invalid Chazal profile for this mass and row count")
        value = dtm.compare(a, b)
        if return_info:
            info.update(original=a.details(), embedded=b.details())
    score = {"distance_to_measure": value}
    return (score, info) if return_info else score
