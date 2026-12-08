"""Registry pages remain usable without external charts or JavaScript."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from agentic_mlops.web.app import create_app
from agentic_mlops.web.reader import get_dataset_diff


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_registry_disambiguates_partial_invalid_and_same_model_selection(tmp_path):
    models = tmp_path / "models"
    model = models / "prototype"
    _write(model / "latest.json", {"version": 2})
    _write(model / "versions/1/lineage.json", {"map50": 0.0})
    _write(model / "versions/2/lineage.json", {"precision": 0.8})
    client = TestClient(create_app(registry_dir=str(models)))

    partial = client.get("/registry/compare?b=prototype%3A2")
    assert partial.status_code == 200
    assert 'for="model-a"' in partial.text and 'for="model-b"' in partial.text
    assert "Choose a baseline and a candidate" in partial.text
    assert "Could not resolve" not in partial.text

    invalid = client.get("/registry/compare?a=prototype%3A9&b=prototype%3A2")
    assert "Could not resolve" in invalid.text and 'role="alert"' in invalid.text

    same = client.get("/registry/compare?a=prototype&b=prototype%3A2")
    assert "Select two different model versions" in same.text

    actual = client.get("/registry/compare?a=prototype%3A1&b=prototype%3A2")
    assert actual.status_code == 200 and "<meter" in actual.text
    assert "0.0000" in actual.text and "—" in actual.text
    assert 'scope="row"' in actual.text

    ranking = client.get("/registry/rank")
    assert 'aria-sort="ascending"' in ranking.text and "data-sort=" in ranking.text
    assert "cdn.jsdelivr.net" not in actual.text + ranking.text


def test_dataset_diff_has_recovery_and_zero_total_is_not_divided(tmp_path):
    datasets = tmp_path / "datasets"
    dataset = datasets / "factory"
    _write(dataset / "latest.json", {"version": 2, "hash": "abcdef"})
    _write(dataset / "versions/1/lineage.json", {"classes": ["alpha"]})
    _write(
        dataset / "versions/2/lineage.json",
        {"classes": ["beta"], "quality_summary": {"class_distribution": {"beta": 0}}},
    )
    client = TestClient(create_app(datasets_dir=str(datasets)))

    invalid = client.get("/datasets/factory/diff?v1=999&v2=2")
    assert invalid.status_code == 404
    assert 'for="v1"' in invalid.text and "Choose available versions" in invalid.text

    quality = client.get("/datasets/factory/quality")
    assert quality.status_code == 200
    assert "0 counted labels" in quality.text and "/datasets/factory#version-1" in quality.text
    assert "cdn.jsdelivr.net" not in quality.text

    diff = client.get("/datasets/factory/diff")
    assert diff.status_code == 200 and "beta" in diff.text
    assert "Class distribution" in diff.text
    assert 'role="region"' in diff.text and 'scope="col"' in diff.text
    comparison = get_dataset_diff(datasets, "factory", 1, 2)
    assert comparison is not None
    assert comparison["fields"]["blocking_issues_count"]["delta"] is None
