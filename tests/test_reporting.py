"""Redacted report exports must not leak sample-level data."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from blindspot import Auditor, Batch, SliceConfig
from blindspot.artifacts import write_batches
from blindspot.cli import main
from blindspot.config import Settings
from blindspot.demo import demo_batches
from blindspot.reporting import export_report, redact_snapshot, render_html
from blindspot.storage import Store

SECRETS = ["SECRET-ID-1", "SECRET-ID-2", "SECRET PREVIEW TEXT", "secret-clinic"]


def snapshot() -> dict[str, Any]:
    return {
        "schema": 1,
        "model_name": "demo-model",
        "dataset_name": "demo-data",
        "task": "binary_classification",
        "class_names": ["ok", "bad"],
        "seed": 7,
        "config": {"alpha": 0.05, "min_support": 30, "bootstrap": 200},
        "counts": {
            "calibration": 0,
            "discovery": 400,
            "confirmation": 200,
            "confirmed": 1,
            "candidates": 1,
            "errors": 20,
        },
        "metrics": {"accuracy": 0.9, "worst_supported_slice": 0.6},
        "resources": {"audit_seconds": 1.5, "process_peak_mib": 128.0},
        "diagnostics": {"converged": True, "method": "gmm", "dimensions": 8},
        "calibration": {
            "temperature": 1.0,
            "fitted": False,
            "before": {"ece": 0.01, "brier": 0.1, "nll": 0.3},
            "after": {"ece": 0.01, "brier": 0.1, "nll": 0.3},
            "reliability_before": [{"confidence": 0.9, "accuracy": 0.9, "n": 200}],
            "reliability_after": [{"confidence": 0.9, "accuracy": 0.9, "n": 200}],
        },
        "samples": [
            {
                "id": "SECRET-ID-1",
                "label": 1,
                "prediction": 0,
                "correct": False,
                "confidence": 0.8,
                "probabilities": [0.8, 0.2],
                "entropy": 0.5,
                "margin": 0.6,
                "loss": 1.6,
                "group": 0,
                "membership": 0.9,
                "x": 0.1,
                "y": 0.2,
                "metadata": {"input": "SECRET PREVIEW TEXT", "clinic": "secret-clinic"},
            }
        ],
        "slices": [
            {
                "group": 0,
                "description": "Clinic secret-clinic",
                "associations": [
                    {
                        "field": "clinic",
                        "value": "secret-clinic",
                        "share": 0.8,
                        "baseline": 0.2,
                        "difference": 0.6,
                    }
                ],
                "discovery_n": 100,
                "examples": ["SECRET-ID-1"],
                "errors": 16,
                "n": 40,
                "error_rate": 0.4,
                "ci": [0.26, 0.55],
                "difference": 0.32,
                "difference_ci": [0.15, 0.48],
                "adjusted_p": 0.001,
                "status": "confirmed",
                "vs_overall": 0.3,
            }
        ],
        "queue": [
            {
                "rank": 1,
                "id": "SECRET-ID-2",
                "group": 0,
                "prediction": 0,
                "confidence": 0.7,
                "entropy": 0.6,
                "membership": 0.9,
                "score": 0.5,
                "metadata": {"input": "SECRET PREVIEW TEXT"},
            }
        ],
        "queue_info": {"budget": 10, "strategy": "failure", "anchors": 0, "pool": 50},
        "run_id": "secret-run",
        "project": "secret-project",
        "input_sha256": "secret-digest",
    }


def test_redacted_html_hides_sample_level_data() -> None:
    doc = snapshot()
    plain = render_html(doc)
    assert "SECRET-ID-1" in plain  # sanity: the fixture really carries secrets
    redacted = render_html(doc, redact=True)
    for secret in SECRETS:
        assert secret not in redacted
    # Aggregate evidence survives: slice error rate, counts, calibration.
    assert "40.0%" in redacted
    assert "Feature cluster 01" in redacted
    assert "Redacted export" in redacted


def test_redacted_json_hides_sample_level_data(tmp_path: Path) -> None:
    doc = snapshot()
    out = export_report(doc, tmp_path / "report.json", redact=True)
    text = out.read_text(encoding="utf-8")
    for secret in SECRETS:
        assert secret not in text
    parsed = json.loads(text)
    assert parsed["redacted"] is True
    assert parsed["samples"] == []
    assert parsed["queue"] == []
    assert parsed["slices"][0]["examples"] == []
    assert parsed["slices"][0]["associations"] == []
    assert parsed["slices"][0]["error_rate"] == 0.4
    assert parsed["counts"]["confirmation"] == 200
    assert parsed["queue_info"]["budget"] == 10
    # Stored-run provenance is removed too.
    for field in ("run_id", "project", "input_sha256"):
        assert field not in parsed
    for secret in ("secret-run", "secret-project", "secret-digest"):
        assert secret not in text


def test_redacted_html_file_and_default_unchanged(tmp_path: Path) -> None:
    doc = snapshot()
    default = export_report(doc, tmp_path / "default.html").read_bytes()
    explicit = export_report(doc, tmp_path / "explicit.html", redact=False).read_bytes()
    assert default == explicit
    assert b"SECRET-ID-1" in default
    redacted = export_report(doc, tmp_path / "redacted.html", redact=True).read_bytes()
    for secret in SECRETS:
        assert secret.encode() not in redacted


def test_redact_snapshot_does_not_mutate_input() -> None:
    doc = snapshot()
    original = deepcopy(doc)
    redact_snapshot(doc)
    render_html(doc, redact=True)
    assert doc == original


def test_redacted_exports_from_a_real_audit(tmp_path: Path) -> None:
    """End to end: a real audit snapshot exported redacted via the SDK.

    Synthetic sample IDs, input previews and metadata values are planted in
    every role; none may survive either redacted export, while the
    aggregate evidence (counts, accuracy, slice sizes, calibration) must.
    """

    def planted(batch: Batch, role: str) -> Batch:
        return Batch(
            [f"SECRET-ID-{role}-{i}" for i in range(len(batch))],
            batch.embeddings,
            probabilities=batch.probabilities,
            labels=batch.labels,
            metadata=[
                {
                    "input": f"SECRET PREVIEW TEXT {role} {i}",
                    "clinic": "secret-clinic" if i % 2 else "public-clinic",
                }
                for i in range(len(batch))
            ],
        )

    data = demo_batches(73)
    audit = Auditor.from_partitions(
        planted(data["discovery"], "discovery"),
        planted(data["confirmation"], "confirmation"),
        calibration=planted(data["calibration"], "calibration"),
        model_name="demo-model",
        dataset_name="demo-data",
        class_names=["ok", "bad"],
        config=SliceConfig(k=5),
        seed=73,
    ).run()
    audit.recommend_samples(
        planted(data["pool"], "pool"), budget=5, anchors=planted(data["anchors"], "anchors")
    )

    doc = audit.snapshot()
    plain = json.dumps(doc)
    for secret in ("SECRET-ID-", "SECRET PREVIEW TEXT", "secret-clinic"):
        assert secret in plain  # sanity: the real snapshot carries them
    assert doc["queue"]  # the labeling queue is populated before redaction

    html = audit.export_report(tmp_path / "redacted.html", redact=True).read_text(encoding="utf-8")
    text = audit.export_report(tmp_path / "redacted.json", redact=True).read_text(encoding="utf-8")
    for secret in ("SECRET-ID-", "SECRET PREVIEW TEXT", "secret-clinic"):
        assert secret not in html
        assert secret not in text

    parsed = json.loads(text)
    assert parsed["redacted"] is True
    assert parsed["samples"] == []
    assert parsed["queue"] == []
    assert all(row["examples"] == [] and row["associations"] == [] for row in parsed["slices"])
    # Aggregate evidence survives unchanged.
    assert parsed["counts"] == doc["counts"]
    assert parsed["metrics"]["accuracy"] == doc["metrics"]["accuracy"]
    assert [row["n"] for row in parsed["slices"]] == [row["n"] for row in doc["slices"]]
    assert [row["errors"] for row in parsed["slices"]] == [row["errors"] for row in doc["slices"]]
    assert parsed["calibration"]["after"] == doc["calibration"]["after"]
    # The contract: model, dataset and class names remain in the export.
    assert parsed["model_name"] == "demo-model"
    assert "demo-model" in html
    assert "Feature cluster" in html


def test_redacted_cli_report_from_a_stored_run(tmp_path: Path) -> None:
    """Stored-run CLI path: `blindspot report --redact` on a validated run.

    The stored snapshot carries run_id/project/input_sha256 plus planted
    sample IDs, previews and metadata; the redacted JSON must omit all of
    them while preserving the aggregate metrics.
    """

    def planted(batch: Batch, role: str) -> Batch:
        return Batch(
            [f"SECRET-ID-{role}-{i}" for i in range(len(batch))],
            batch.embeddings,
            probabilities=batch.probabilities,
            labels=batch.labels,
            metadata=[
                {
                    "input": f"SECRET PREVIEW TEXT {role} {i}",
                    "clinic": "secret-clinic" if i % 2 else "public-clinic",
                }
                for i in range(len(batch))
            ],
        )

    data = demo_batches(73)
    bundle = tmp_path / "predictions.npz"
    write_batches(
        bundle,
        {
            role: planted(batch, role)
            for role, batch in data.items()
            if role in {"discovery", "confirmation", "calibration", "pool", "anchors"}
        },
    )
    home = tmp_path / "home"
    store = Store(home)
    store.create_project("secret-project", "Secret Project")
    store.register(
        "secret-project",
        "secret-run",
        bundle,
        Settings(model_name="demo-model", dataset_name="demo-data", slices=SliceConfig(k=5)),
    )
    store.process("secret-run", "validated")
    stored = store.snapshot("secret-run")
    plain = json.dumps(stored)
    for secret in ("SECRET-ID-", "SECRET PREVIEW TEXT", "secret-clinic"):
        assert secret in plain  # sanity: the stored snapshot carries them
    for field in ("run_id", "project", "input_sha256"):
        assert field in stored

    out = tmp_path / "redacted.json"
    assert (
        main(
            [
                "report",
                "--home",
                str(home),
                "--run-id",
                "secret-run",
                "--output",
                str(out),
                "--redact",
            ]
        )
        == 0
    )
    text = out.read_text(encoding="utf-8")
    for secret in ("SECRET-ID-", "SECRET PREVIEW TEXT", "secret-clinic", "secret-run"):
        assert secret not in text
    parsed = json.loads(text)
    for field in ("run_id", "project", "input_sha256"):
        assert field not in parsed
    assert parsed["redacted"] is True
    assert parsed["samples"] == []
    assert parsed["queue"] == []
    # Aggregate metrics survive unchanged.
    assert parsed["counts"] == stored["counts"]
    assert parsed["metrics"] == stored["metrics"]
    assert [row["n"] for row in parsed["slices"]] == [row["n"] for row in stored["slices"]]
