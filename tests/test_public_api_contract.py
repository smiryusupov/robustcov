from __future__ import annotations

import importlib.resources
import json

import robustcov as rc
import robustcov.experimental as experimental


TIERS = ("stable_top_level", "provisional_top_level", "experimental_top_level")


def _manifest() -> dict[str, object]:
    text = (
        importlib.resources.files("robustcov")
        .joinpath("_public_api.json")
        .read_text(encoding="utf-8")
    )
    return json.loads(text)


def test_every_top_level_export_is_classified_exactly_once():
    manifest = _manifest()
    classified = [name for tier in TIERS for name in manifest[tier]]
    assert len(classified) == len(set(classified))
    assert set(classified) == set(rc.__all__)


def test_experimental_namespace_matches_manifest():
    manifest = _manifest()
    assert set(manifest["experimental_namespace"]) == set(experimental.__all__)


def test_manifest_version_matches_runtime():
    assert _manifest()["package_version"] == rc.__version__


def test_manifest_symbols_are_bound_in_the_declared_namespace():
    manifest = _manifest()
    for tier in TIERS:
        for name in manifest[tier]:
            assert hasattr(rc, name), (tier, name)
    for name in manifest["experimental_namespace"]:
        assert hasattr(experimental, name), name


def test_stable_tier_is_exactly_the_completed_book_estimator_set():
    # Chapters 5–9 and R2, including nested CellPCA and RegularizedCauchy.
    expected = ['CellMCD', 'CellPCA', 'CellRCov', 'DDC', 'DetMM', 'DetS', 'FastMCD', 'MRCD', 'OGK', 'PrincipalComponentPursuit', 'RegularizedCauchy', 'RegularizedTyler', 'RobustGraphicalLasso', 'SGLASSO', 'StudentTMaximumLikelihood', 'StudentTScatter', 'TylerShape']
    manifest = _manifest()
    assert manifest["stable_top_level"] == expected
    for name in expected:
        assert isinstance(getattr(rc, name), type)
        assert rc.canonical_method_name(name) == name
    # Do not implicitly promote aliases, future workflows or helper functions.
    assert {"PCP", "MinCovDet", "CellwiseRobustPCA", "SpatialSignGraphicalLasso", "RobustFactorModel",
            "RobustScatterPCA", "RobustMedianImputer", "get_num_threads",
            "spatial_kendall_matrix"} <= set(manifest["provisional_top_level"])
    assert set(manifest["experimental_top_level"]) == {
        "HellingerRegularizedTyler", "OnlineRobustSubspaceTracker", "OnlineSubspaceUpdate"
    }
