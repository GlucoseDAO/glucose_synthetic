"""Evidence regressions: protect the grant report from unsupported conclusions."""
from __future__ import annotations

import json
import shutil

import pytest

from synthetic.milestone9 import DEFAULT_EVIDENCE, evidence_record_path, replay, verify_evidence


@pytest.fixture(scope="module")
def comparison():
    return replay(DEFAULT_EVIDENCE)


def row(comparison, label, pair="ilet"):
    return next(r for r in comparison["results"] if r["label"] == label and r["pair"] == pair)


def test_real_and_synthetic_one_day_results_preserve_accuracy_tradeoff(comparison):
    baseline = row(comparison, "R119_scratch")
    synthetic = row(comparison, "R120_pretrain")
    fine = row(comparison, "R119_finetune")
    assert baseline["strict_mard"] == pytest.approx(19.265)
    assert fine["strict_mard"] - baseline["strict_mard"] == pytest.approx(0.035)
    assert baseline["past_route_sign_passes"] == 1
    assert synthetic["past_route_sign_passes"] == 4
    assert synthetic["routes"]["bolus_at_origin"]["change_120min_mgdl"] == pytest.approx(-30.025)
    assert baseline["routes"]["bolus_at_origin"]["sign"] is False
    assert synthetic["routes"]["bolus_at_origin"]["sign"] is True


def test_physio_pretraining_does_not_establish_unique_or_accuracy_benefit(comparison):
    real = row(comparison, "R80_real_physio")
    fine = row(comparison, "R125_finetune")
    ordinary = row(comparison, "R124_finetune")
    assert real["strict_mard"] < ordinary["strict_mard"] < fine["strict_mard"]
    assert fine["routes"]["carbs_logged_at_origin"]["sign"] is False
    assert fine["comparison_group"] == "streaming"
    assert row(comparison, "R125_pretrain")["input_steps"] == 4032
    assert all(r["physio_weight"] == 0 and r["input_steps"] == 288
               for r in comparison["results"] if r["comparison_group"] == "one_day")


def test_historical_context_and_distinct_accuracy_readings_are_not_hidden(comparison):
    assert comparison["protocol"]["fresh_inference"] is False
    assert "announced future carbs" in comparison["protocol"]["warning"]
    pre = row(comparison, "R125_pretrain")
    assert pre["strict_mard"] == pytest.approx(22.02)
    assert pre["probe_withheld_mard"] == pytest.approx(22.148)
    assert pre["origins"] == 3173
    assert row(comparison, "R119_scratch", "livia")["origins"] == 219


def test_modified_source_evidence_is_rejected(tmp_path):
    evidence = tmp_path / "milestone9"
    shutil.copytree(DEFAULT_EVIDENCE, evidence)
    manifest = json.loads((evidence / "IMPORT_MANIFEST.json").read_text())
    target = evidence / evidence_record_path(manifest["records"][0]["file"])
    target.write_bytes(target.read_bytes() + b"\nchanged")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_evidence(evidence)
