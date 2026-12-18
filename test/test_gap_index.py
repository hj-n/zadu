import numpy as np
import pytest
from scipy.spatial import Delaunay, distance
from scipy.spatial.distance import pdist, squareform

from zadu import MEASURE, ZADU, make_spec
from zadu.measures import gap_index


def _reference_fixture():
    rng = np.random.default_rng(2026)
    orig = rng.normal(size=(40, 5))
    emb = orig[:, :2] + 0.05 * rng.normal(size=(40, 2))
    return orig, emb


def test_gap_index_matches_upstream_reference_implementation():
    orig, emb = _reference_fixture()

    # Golden value from jros/gap-index revision
    # 0a11e4887864fe5d41526d8487eea33685b8f0b4.
    expected = 0.45016282211761127

    result = gap_index.compute(orig, emb)

    assert result.score == pytest.approx(expected, abs=1e-12)
    assert result.triangles.shape[1] == 3
    assert result.deformations.shape == (result.triangles.shape[0],)
    assert np.all((result.deformations >= -1.0) & (result.deformations <= 1.0))
    assert np.sum(result.original_relative_areas) == pytest.approx(1.0)
    assert np.sum(result.embedded_relative_areas) == pytest.approx(1.0)


def test_gap_index_precomputed_distances_match_coordinate_input():
    orig, emb = _reference_fixture()
    distance_matrix = squareform(pdist(orig))

    coordinate_score = gap_index.gap_index(orig, emb)
    precomputed_score = gap_index.gap_index(distance_matrix, emb, metric="precomputed")

    assert precomputed_score == pytest.approx(coordinate_score, abs=1e-12)


@pytest.mark.parametrize("duplicate", [True, False])
def test_euclidean_areas_match_independent_svd(duplicate):
    orig, emb = _reference_fixture()
    if duplicate:
        orig[1] = orig[0]
        orig[3] = orig[2]
    triangles = Delaunay(emb).simplices
    blocks = orig[triangles]
    areas = np.prod(
        np.linalg.svd(blocks[:, 1:] - blocks[:, :1], compute_uv=False), axis=1
    )
    actual = gap_index._compute_areas(orig, triangles, "euclidean")
    np.testing.assert_allclose(actual, areas / areas.sum(), rtol=2e-15, atol=3e-17)


def test_precomputed_areas_match_scalar_oracle():
    orig, emb = _reference_fixture()
    triangles = Delaunay(emb).simplices
    matrix = squareform(pdist(orig))
    expected = []
    for i, j, k in triangles:
        a, b, c = matrix[i, j], matrix[i, k], matrix[j, k]
        s = (a + b + c) / 2
        expected.append(np.sqrt(s * (s - a) * (s - b) * (s - c)))
    actual = gap_index._compute_areas(matrix, triangles, "precomputed")
    np.testing.assert_allclose(
        actual, expected / np.sum(expected), rtol=2e-15, atol=3e-17
    )


def test_euclidean_area_blocks_preserve_results(monkeypatch):
    orig, emb = _reference_fixture()
    triangles = Delaunay(emb).simplices
    expected = gap_index._compute_areas(orig, triangles, "euclidean")
    bytes_for_one_row = 3 * orig.shape[1] * 8 + 6 * 8
    monkeypatch.setattr(gap_index, "_AREA_WORK_BYTES", bytes_for_one_row)

    actual = gap_index._compute_areas(orig, triangles, "euclidean")

    assert gap_index._area_block_rows(orig) == 1
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


def test_precomputed_area_blocks_preserve_results(monkeypatch):
    orig, emb = _reference_fixture()
    triangles = Delaunay(emb).simplices
    distance_matrix = squareform(pdist(orig))
    expected = gap_index._compute_areas(distance_matrix, triangles, "precomputed")
    monkeypatch.setattr(gap_index, "_AREA_WORK_BYTES", 64)

    actual = gap_index._compute_areas(distance_matrix, triangles, "precomputed")

    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


def test_callable_metric_retains_scalar_compatibility_path():
    orig, emb = _reference_fixture()
    calls = 0

    def counted_cityblock(left, right):
        nonlocal calls
        calls += 1
        return distance.cityblock(left, right)

    result = gap_index.compute(orig, emb, metric=counted_cityblock)

    assert calls == 3 * len(result.triangles)
    assert result.score == pytest.approx(
        gap_index.gap_index(orig, emb, metric="cityblock"),
        abs=1e-12,
    )


def test_custom_lengths_validate_used_triangles():
    x, y = _reference_fixture()
    with pytest.raises(ValueError, match="triangle inequality"):
        gap_index.compute(np.array([[0], [1], [2]]), y[:3], metric="sqeuclidean")
    with pytest.raises(ValueError, match="finite and non-negative"):
        gap_index.compute(x, y, metric=lambda a, b: np.nan)


def test_gap_index_is_invariant_to_rigid_transform_and_uniform_scaling():
    rng = np.random.default_rng(7)
    orig = rng.normal(size=(50, 2))
    angle = np.deg2rad(37)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    emb = 7.5 * (orig @ rotation) + np.array([13.0, -4.0])

    assert gap_index.gap_index(orig, emb) == pytest.approx(0.0, abs=1e-12)


def test_gap_index_accepts_scipy_metric_names_and_callables():
    orig, emb = _reference_fixture()

    named = gap_index.gap_index(orig, emb, metric="cityblock")
    callable_score = gap_index.gap_index(orig, emb, metric=distance.cityblock)

    assert named == pytest.approx(callable_score, abs=1e-12)


def test_gap_index_runs_through_short_and_typed_zadu_specs():
    orig, emb = _reference_fixture()

    short_score = ZADU([{"id": "gi", "params": {}}], orig).measure(emb)[0]
    typed_score = ZADU([make_spec(MEASURE.GI)], orig).measure(emb)[0]

    assert short_score == typed_score
    assert short_score["gap_index"] == pytest.approx(0.45016282211761127)


def test_gap_index_rejects_non_2d_and_degenerate_embeddings():
    orig, emb = _reference_fixture()

    with pytest.raises(ValueError, match="2D embedding"):
        gap_index.compute(orig, np.column_stack([emb, np.zeros(len(emb))]))

    collinear = np.column_stack([np.arange(len(orig)), np.zeros(len(orig))])
    with pytest.raises(ValueError, match="non-collinear"):
        gap_index.compute(orig, collinear)


def test_gap_index_validates_precomputed_distance_matrices():
    orig, emb = _reference_fixture()
    distance_matrix = squareform(pdist(orig))
    distance_matrix[0, 1] += 1.0

    with pytest.raises(ValueError, match="symmetric"):
        gap_index.compute(distance_matrix, emb, metric="precomputed")


def test_gap_index_rejects_unknown_metric_names():
    orig, emb = _reference_fixture()

    with pytest.raises(ValueError, match="Unknown scipy distance metric"):
        gap_index.compute(orig, emb, metric="not-a-distance")


@pytest.mark.parametrize("shift", range(4))
def test_square_fan_uses_coordinates_and_restores_row_ids(shift):
    x = np.array([[0, 0], [3, 0], [2, 2], [0, 3]])
    y = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    ids = np.roll(np.arange(4), shift)
    r = gap_index.compute(x[ids], y[ids])
    assert {tuple(sorted(t)) for t in ids[r.triangles]} == {(0, 1, 2), (0, 2, 3)}
    assert r.score == 0


def test_distinct_vertices_survive_and_exact_duplicates_fail():
    x = np.array([[0, 0], [1, 0], [0, 1], [2, 2], [50, 50]], float)
    y = x.copy()
    y[-1] = 1e-16
    result = gap_index.compute(x, y)
    assert set(result.triangles.flat) == set(range(5))
    assert result.score == pytest.approx(0.8473609129814551, abs=1e-15)
    y[-1] = 0
    with pytest.raises(ValueError, match="duplicate"):
        gap_index.compute(x, y)
    with pytest.raises(ValueError, match="duplicate"):
        ZADU([make_spec("gi")], x).measure(y)


def test_floor_changes_only_signed_denominators():
    x = np.array([[0.25, 0.25], [1, 0], [0, 1], [1e6, 1e6]])
    y = x.copy()
    y[0] = 0
    specs = [make_spec("gi"), make_spec("gap_index", denominator_floor=1e-6)]
    scores = ZADU(specs, x).measure(y)
    r = gap_index.compute(x, y)
    legacy = gap_index.compute(x, y, denominator_floor=1e-6)
    assert scores == [{"gap_index": r.score}, {"gap_index": legacy.score}]
    p, q = r.original_relative_areas, r.embedded_relative_areas
    v = sum(abs(p - q)) / 2
    assert r.score == pytest.approx(2 * v / (1 + v), rel=1e-14, abs=0)
    assert 0 < legacy.score < r.score
    np.testing.assert_array_equal(legacy.original_relative_areas, p)
    np.testing.assert_array_equal(legacy.embedded_relative_areas, q)
    w = np.maximum(p, q)
    np.testing.assert_array_equal(legacy.deformations, (q - p) / np.maximum(w, 1e-6))
    assert legacy.score == pytest.approx(
        w @ abs(legacy.deformations) / sum(w), abs=1e-18
    )


@pytest.mark.parametrize("floor", [True, -1, np.inf, np.nan, None, [0.0], "1"])
def test_invalid_floor(floor):
    x, y = _reference_fixture()
    with pytest.raises((ValueError, TypeError), match="denominator_floor"):
        gap_index.measure(x, y, denominator_floor=floor)
    with pytest.raises((ValueError, TypeError), match="denominator_floor"):
        ZADU([make_spec("gi", denominator_floor=floor)], x).measure(y)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_extreme_scales_and_local_zero(scale):
    x = np.array([[0, 0], [1, 0], [2, 0], [0, 1]]) * scale
    y = np.array([[0, 0], [1, 0], [0, 1], [2, 2]]) * scale
    r = gap_index.compute(x, y)
    assert r.score == pytest.approx(0.4)
    assert set(r.deformations) == {1, -0.25}
    with pytest.raises(ValueError, match="zero"):
        gap_index.compute(x[:3], y[:3])
    dm = squareform(pdist([[0.25, 0.25], [1, 0], [0, 1], [2, 2]])) * scale
    assert gap_index.gap_index(dm, y, "precomputed") == pytest.approx(6 / 31)
    dm[0, 1] = dm[1, 0] = 4 * scale
    with pytest.raises(ValueError, match="triangle inequality"):
        gap_index.compute(dm, y, "precomputed")


def test_empty_circle_fan_with_more_than_four_points(monkeypatch):
    from zadu.kernels import gap

    y = np.array([[5, 0], [3, 4], [-3, 4], [-5, 0], [-3, -4], [3, -4]])

    def failed_seed(*args):
        raise gap.QhullError("no seed")

    expected = {(0, 1, 3), (1, 2, 3), (3, 4, 5), (0, 3, 5)}
    for use_fallback in (False, True):
        if use_fallback:
            monkeypatch.setattr(gap, "Delaunay", failed_seed)
        r = gap_index.compute(y, y)
        assert set(map(tuple, r.triangles)) == expected
        assert r.score == 0


@pytest.mark.parametrize("kind", ["asymmetric", "diagonal"])
def test_matrix_validation_is_exact(kind):
    x, y = _reference_fixture()
    matrix = squareform(pdist(x))
    i = 1 if kind == "asymmetric" else 0
    matrix[0, i] += 1e-10
    with pytest.raises(ValueError, match=r"symmetric|diagonal"):
        gap_index.compute(matrix, y, metric="precomputed")


@pytest.mark.parametrize("metric", ["euclidean", "cityblock"])
@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.float32, np.float64])
def test_exact_integer_blocks_match_scalar_and_scheduled(monkeypatch, metric, dtype):
    rng = np.random.default_rng(42)
    x = rng.integers(0, 17, size=(65, 64)).astype(dtype)[:, ::-1]
    x[1] = x[0]
    y = rng.normal(size=(len(x), 2))
    fast = gap_index.compute(x, y, metric)
    assert (
        ZADU([make_spec("gi", metric=metric)], x).measure(y)[0]["gap_index"]
        == fast.score
    )
    np.testing.assert_array_equal(
        gap_index._compute_areas(x, fast.triangles, metric, work_bytes=1),
        fast.original_relative_areas,
    )
    monkeypatch.setattr(gap_index, "_integer_area_squares", lambda *args: None)
    monkeypatch.setattr(gap_index, "_split_area_squares", lambda *args: None)
    scalar = gap_index.compute(x, y, metric)
    assert fast.score == scalar.score
    np.testing.assert_array_equal(fast.deformations, scalar.deformations)
    np.testing.assert_array_equal(
        fast.original_relative_areas, scalar.original_relative_areas
    )


@pytest.mark.parametrize("city,span", [(False, 38967), (True, 9184)])
def test_integer_area_bound_and_fallback(city, span):
    idx = np.array([[0, 1, 2]])
    for offset in [0, -(1 << 63), (1 << 63) - 1 - span]:
        x = np.array([[0, 0], [span, span], [span, span - 1]], dtype=np.int64) + offset
        expected = gap_index._coordinate_squared(*x.tolist(), city)
        assert gap_index._integer_area_squares(x, idx, city) == [expected]
    for x in [
        np.array([[0, 0], [span + 1, 0], [0, 1]]),
        np.array([[0, 0], [0.5, 0], [0, 1]]),
        np.full((3, 2), 1 << 63, dtype=np.uint64),
        np.full((3, 2), 1e200),
    ]:
        assert gap_index._integer_area_squares(x, idx, city) is None


@pytest.mark.parametrize("height", [1, 2])
@pytest.mark.parametrize("correct", [True, False])
def test_seed_certification_checks_illegal_and_tied_edges(monkeypatch, height, correct):
    from types import SimpleNamespace

    from zadu.kernels import gap

    # Sorted by coordinate. Both an illegal diagonal and a tie must select 0--3.
    y = np.array([[0, 0], [0, 2], [2, 0], [2, height]], dtype=float)
    seed = [[0, 2, 3], [0, 3, 1]] if correct else [[0, 2, 1], [1, 2, 3]]
    monkeypatch.setattr(
        gap, "Delaunay", lambda _: SimpleNamespace(simplices=np.array(seed))
    )
    if correct:
        monkeypatch.setattr(gap, "_legalize", lambda *_: pytest.fail("already legal"))
    triangles, _ = gap.triangulate(y)
    np.testing.assert_array_equal(triangles, [[0, 1, 3], [0, 2, 3]])


@pytest.mark.parametrize("city", [False, True])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_split_edges_match_arbitrary_precision_before_normalization(city, dtype):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 16)).astype(dtype)[:, ::-1]
    x[1] = x[0]
    x[2] = 0
    x[3] = 2 * x[0]
    x[4] = np.nextafter(x[3], dtype(0))
    idx = np.array([[0, i, i + 1] for i in range(1, len(x) - 1)])
    rows, unit = gap_index.integer_rows(x.tolist())
    expected = [
        gap_index._coordinate_squared(rows[i], rows[j], rows[k], city)
        for i, j, k in idx
    ]
    assert gap_index._split_area_squares(x, idx, city) == (expected, unit)


@pytest.mark.parametrize("metric", ["euclidean", "cityblock"])
def test_split_blocks_share_units_and_retain_regional_results(metric, monkeypatch):
    x, y = _reference_fixture()
    x[0] *= 2.0**-12
    result = gap_index.compute(x, y, metric)
    assert (
        ZADU([make_spec("gi", metric=metric)], x).measure(y)[0]["gap_index"]
        == result.score
    )
    for size in (1, 32, 45):
        actual = gap_index._compute_areas(
            x, result.triangles, metric, size * gap_index.gap_row_bytes(x.shape[1])
        )
        np.testing.assert_array_equal(actual, result.original_relative_areas)
    monkeypatch.setattr(gap_index, "_split_area_squares", lambda *args: None)
    scalar = gap_index.compute(x, y, metric)
    assert scalar.score == result.score
    np.testing.assert_array_equal(scalar.deformations, result.deformations)


def test_split_scale_subnormals_and_coefficient_limit():
    # 3*d*2**60 fits int64 at d=2 and exceeds it at d=3.
    x = np.array([[2.0**88, -(2.0**88)], [0, 0], [1, 2]])
    idx = np.array([[0, 1, 2]])
    rows, _ = gap_index.integer_rows(x.tolist())
    assert gap_index._split_area_squares(x, idx, False) == (
        [gap_index._coordinate_squared(*rows, False)],
        1,
    )
    assert gap_index._split_coordinates(np.column_stack((x, x[:, 0]))) is None
    assert gap_index._split_coordinates(np.array([[1e-300, 1e300]])) is None
    tiny = np.nextafter(0.0, 1.0)
    y = np.array([[tiny, 0], [0, -tiny], [0, 0]])
    assert gap_index._split_area_squares(y, idx, False) == ([1], 1 << 1074)


@pytest.mark.parametrize("scale", [2.0**-200, 1.0, 2.0**200])
def test_circle_filter_preserves_one_ulp_diagonal_changes(scale):
    from zadu.kernels import gap

    for height, diagonal in [
        (np.nextafter(1.0, 0.0), {0, 3}),
        (1.0, {0, 3}),
        (np.nextafter(1.0, 2.0), {1, 2}),
    ]:
        y = scale * np.array([[0, 0], [0, 1], [1, 0], [1, height]])
        faces, shares = gap.triangulate(y)
        assert set(faces[0]) & set(faces[1]) == diagonal
        assert sum(shares) == pytest.approx(1)


def test_mesh_rejects_repeated_directed_edges_and_incorrect_boundary():
    from zadu.kernels import gap

    seed = np.array([[0, 2, 3], [0, 3, 1]])
    hull = [0, 2, 3, 1]
    assert gap._mesh_edges(seed, 4, hull).shape == (1, 4)
    assert gap._mesh_edges(seed, 4, hull[::-1]) is None
    assert gap._mesh_edges(np.vstack([seed, seed[0]]), 4, hull) is None
    assert gap._mesh_edges(np.array([[0, 2, 3], [0, 1, 3]]), 4, hull) is None
