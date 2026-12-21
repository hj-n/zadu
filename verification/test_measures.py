"""Registry coverage, recorded evidence, analytical checks and runnable examples."""

import math
import re

import pytest
from threadpoolctl import threadpool_limits

from zadu.registry import METRICS

from .checks import ROOT, compare_values, read, seeded
from .reference import classes, neighbors, pairs
from .report import README, STATUS, readme_page, specification, status_page, verify

DOCS = ROOT.parent / "docs"
OTHER = [metric for metric in METRICS if metric.alias != "tnc"]


def test_registry_coverage():
    assert {p.stem for p in (ROOT / "metrics").glob("*.json")} == {
        metric.id for metric in METRICS
    }
    assert {p.stem for p in (ROOT / "results").glob("*.json")} == {
        metric.alias for metric in METRICS
    }
    reports = {m.alias: read(f"results/{m.alias}.json") for m in METRICS}
    assert STATUS.read_text(encoding="utf-8") == status_page(reports)
    index = (DOCS / "measures/index.md").read_text(encoding="utf-8")
    for metric in METRICS:
        spec = specification(metric)
        guide = ROOT.parent / spec["documentation"]
        assert guide.is_file() and f"]({guide.name})" in index
        assert spec["sources"] and all(
            item["url"].startswith("https://") and item["location"]
            for item in spec["sources"]
        )


@pytest.mark.parametrize("metric", OTHER, ids=lambda m: m.alias)
def test_public_comparisons_and_recorded_evidence(metric):
    spec = specification(metric)
    assert spec["metric_id"] == metric.id and spec["schema_version"] == 1
    assert set(spec["profiles"]["released"]["paths"]) == {"direct", "runner"}
    assert spec["comparison"]["relative_tolerance"] == 0
    tol = spec["comparison"]["absolute_tolerance"]
    cases = read(spec["fixtures"])
    by_id = {c["id"]: c for c in cases}
    assert len(by_id) == len(cases)
    design = [c["id"] for c in cases if c.get("profile") == "reference_only"]
    released = set(by_id) - set(design)
    assert released
    for report in (read(f"results/{metric.alias}.json"), verify(metric)):
        assert report["metric_id"] == metric.id
        assert report["comparison"] == spec["comparison"]
        assert report["review"] == spec["review"]
        assert report["reference_only"] == design
        checks = report["comparisons"]
        assert sorted((c["case"], c["path"]) for c in checks) == sorted(
            (key, path) for key in released for path in ("direct", "runner")
        )
        keys = set().union(*(c["scores"] for c in checks))
        assert keys == set(spec["outputs"]["global_keys"])
        assert bool(spec["outputs"]["local_keys"]) == metric.supports_local
        assert report["max_abs_error"] == max(c["max_abs_error"] for c in checks)
        for c in checks:
            case = by_id[c["case"]]
            assert 0 <= c["max_abs_error"] <= tol
            assert c["local_keys"] == sorted(spec["outputs"]["local_keys"])
            compare_values(c["scores"], c["expected"], tol)
            if metric.alias == "snc":
                assert c["partitions"] == 2 * case["params"]["iteration"]
            else:
                compare_values(c["expected"], case["expected"], tol)
            if metric.alias == "gi" and c["path"] == "direct":
                regions = c["regions"]
                assert regions["deformation_atol"] == case.get("deformation_atol", tol)
                assert regions["deformation_error"] <= regions["deformation_atol"]
                assert max(regions["share_error"], regions["formula_error"]) <= tol


def python_blocks(path, language="python"):
    return re.findall(
        r"\x60{3}" + language + r"\n(.*?)\n\x60{3}",
        path.read_text(encoding="utf-8"),
        re.S,
    )


def test_readme_tables_and_links():
    text = README.read_text(encoding="utf-8")
    reports = {m.alias: read(f"results/{m.alias}.json") for m in METRICS}
    assert readme_page(reports) == text
    table = text.split("<!-- BEGIN measures -->")[1].split("<!-- END measures -->")[0]
    assert sorted(re.findall(r"\| `(\w+)` \|", table)) == sorted(reports)
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith("#"):
            assert f"## {target[1:].replace('-', ' ')}\n" in text.lower()
        elif not target.startswith("https://"):
            filename, _, anchor = target.partition("#")
            path = README.parent / filename
            assert path.is_file(), target
            if anchor:
                heading = anchor.replace("-", " ")
                assert (
                    f"## {heading}\n" in path.read_text(encoding="utf-8").lower()
                ), target


def check_comparison_table(path, scores):
    text = path.read_text(encoding="utf-8").replace("**", "")
    for name, (tnc, stress) in zip(("PCA", "Isomap"), scores, strict=True):
        assert (
            f"| {name} | {tnc['trustworthiness']:.3f} | {tnc['continuity']:.3f} | "
            f"{stress['scale_normalized_stress']:.3f} |"
        ) in text


def test_readme_examples():
    scope = {}
    blocks = python_blocks(README)
    with threadpool_limits(limits=1):
        for block in blocks:
            exec(compile(block, str(README), "exec"), scope)
    check_comparison_table(README, scope["scores"])
    assert scope["local_scores"][0]["local_trustworthiness"].shape == (800,)
    assert scope["item"].index == 1


def test_training_examples():
    torch = pytest.importorskip("torch")
    guide = DOCS / "guides/training.md"
    # The README reserves py fences for examples requiring the torch extra.
    (training,) = python_blocks(README, "py")
    start, compare, history, encoder, labeled = python_blocks(guide)
    with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
        scope = {}
        exec(compile(python_blocks(README)[0], str(README), "exec"), scope)
        exec(compile(training, str(README), "exec"), scope)
        example = {}
        for block in (start, compare, history):
            exec(compile(block, str(guide), "exec"), example)
        torch.testing.assert_close(scope["refined"], example["both"])
        assert len(example["history"]["loss"]) == 201
        assert example["keep"].shape == (800, 2)

        model = {}
        exec(compile(encoder, str(guide), "exec"), model)
        assert model["projected"].shape == (100, 2)
        for parameter in model["encoder"].parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()

        iris = {}
        exec(compile(labeled, str(guide), "exec"), iris)
        assert iris["end"].shape == (150, 2)


@pytest.fixture(scope="module")
def quickstart():
    path = DOCS / "getting-started/quickstart.md"
    scope = {}
    exec(compile(python_blocks(path)[0], str(path), "exec"), scope)
    return {key: scope[key] for key in ("original", "projection", "labels", "ZADU")}


@pytest.mark.parametrize("metric", METRICS, ids=lambda m: m.alias)
def test_guide_example(metric, quickstart):
    spec = specification(metric)
    path = ROOT.parent / spec["documentation"]
    blocks = python_blocks(path)
    assert blocks
    scope = quickstart.copy()
    with seeded(0), threadpool_limits(limits=1):
        for block in blocks:
            exec(compile(block, str(path), "exec"), scope)
    assert scope["specs"][0]["id"] == metric.alias
    if metric.alias == "gi":
        assert scope["result"].score == pytest.approx(scope["score"])
    else:
        keys = (
            spec["outputs"] if metric.alias == "tnc" else spec["outputs"]["global_keys"]
        )
        assert scope["scores"] and set(scope["scores"]) <= set(keys)
        assert all(math.isfinite(v) for v in scope["scores"].values())


@pytest.mark.parametrize(
    "metric",
    [m for m in METRICS if m.alias not in {"snc", "c_evm"}],
    ids=lambda m: m.alias,
)
def test_measure_training_examples(metric, quickstart):
    pytest.importorskip("torch")
    path = ROOT.parent / specification(metric)["documentation"]
    # As in the README, py fences are for optional training examples.
    training = python_blocks(path, "py")
    assert training
    scope = quickstart.copy()
    with seeded(0), threadpool_limits(limits=1):
        for block in python_blocks(path):
            exec(compile(block, str(path), "exec"), scope)
        for block in training:
            exec(compile(block, str(path), "exec"), scope)
            assert all(math.isfinite(value) for value in scope["history"]["loss"])


def test_distance_ranks_and_uniform_scaling():
    assert pairs.midranks([3, 0, 3]) == [2.5, 1, 2.5]
    x, y = [[0], [1], [4]], [[0], [2], [8]]
    assert pairs.pairs("stress", x, y)[0]["stress"] == 1
    assert pairs.pairs("sn_stress", x, y)[0]["scale_normalized_stress"] == 0
    assert neighbors.ranks("lcmc", x, y, None, 2)[0]["lcmc"] == 0


def test_coincident_centroids_and_shared_priorities():
    x = [[-1], [1], [-2], [2]]
    labels = [0, 0, 1, 1]
    assert classes.dsc(x, labels, strict=True) == 0
    assert classes.dsc(x, labels) == 0.5
    y = [[0], [0], [1], [-1]]
    scores, _ = neighbors.ranks("ca_tnc", y, y, labels, 1, tie_method="expected")
    assert scores == {"ca_trustworthiness": 1, "ca_continuity": 1}


def test_migration_examples_and_measure_coverage():
    path = DOCS / "guides/migration.md"
    guide = path.read_text(encoding="utf-8")
    for metric in METRICS:
        assert f"[`{metric.alias}`]" in guide
    scope = {}
    for block in python_blocks(path):
        exec(compile(block, str(path), "exec"), scope)
    assert scope["expected"] == pytest.approx(
        dict(trustworthiness=41 / 48, continuity=41 / 48)
    )
    assert scope["indexed"] == dict(trustworthiness=1.0, continuity=1.0)
    assert scope["coverage"] == [0.8, 1.0]


def test_measure_chooser_matches_registry():
    guide = (DOCS / "guides/choosing-measures.md").read_text(encoding="utf-8")
    rows = re.findall(
        r"^\| \[`(\w+)`\]\(\.\./(measures/[^)]+)\).*?\| (Yes|No) \| (Yes|No) \|$",
        guide,
        re.M,
    )
    assert len(rows) == len(METRICS)
    assert {
        alias: ("docs/" + path, labels == "Yes", pointwise == "Yes")
        for alias, path, labels, pointwise in rows
    } == {
        m.alias: (specification(m)["documentation"], m.needs_label, m.supports_local)
        for m in METRICS
    }


def run_examples(page, inputs=None):
    path = DOCS / f"{page}.md"
    blocks = python_blocks(path)
    assert blocks
    scope = dict(inputs or {})
    with threadpool_limits(limits=1):
        for block in blocks:
            exec(compile(block, str(path), "exec"), scope)
    return scope


@pytest.mark.parametrize(
    "page",
    [
        "backends",
        "guides/choosing-measures",
        "guides/evaluating-projections",
        "guides/execution",
        "guides/local-scores",
        "performance/index",
        "reference/configuration",
        "reference/direct-measures",
    ],
)
def test_examples_using_quickstart_data(page, quickstart):
    run_examples(page, quickstart)


def test_quickstart_output(capsys):
    run_examples("getting-started/quickstart")
    output = capsys.readouterr().out
    guide = (DOCS / "getting-started/quickstart.md").read_text(encoding="utf-8")
    assert re.search(r"`{3}text\n(.*?)\n`{3}", guide, re.S)[1] in output
    assert f"{float(output.splitlines()[-1]):.1%}" in guide


def test_comparison_tables_and_pointwise_example():
    scope = run_examples("guides/comparing-embeddings")
    scores = [global_scores for global_scores, _ in scope["results"]]
    for page in ("index.md", "guides/comparing-embeddings.md"):
        check_comparison_table(DOCS / page, scores)
    for _, local in scope["results"]:
        assert local[0]["local_trustworthiness"].shape == (800,)
        assert local[1] is None
    assert len(scope["worst"]) == 5
    assert all(len(scores) == 3 for scores in scope["by_width"])


def test_reproducibility_example():
    scope = run_examples("guides/reproducibility")
    assert scope["record"]["effective"][1]["n_triplets"] == 6000
    assert scope["repeated_scores"] == scope["record"]["scores"]


def test_streaming_example():
    batch = run_examples("guides/many-projections")
    assert batch["runner"].last_run_info["embedding_count"] == 3
