"""The synthetic CLI: gate, report, low-data manifest, knob search, and the polars grid fill."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from common.manifest import build_manifest, load_manifest, subjects_with_role, write_manifest
from synthetic.ops import (
    DEFAULT_WORKERS,
    best_epoch_row,
    cohort_distance,
    gap_free_segments,
    metrics_from_cohort,
    metrics_of,
    perturb_tuning,
    shrink_manifest,
)
from synthetic.generators.registry import DEFAULT_GENERATOR, available_generators, get_generator
from synthetic.generators.uva_padova import Tuning


def _distance_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "metric": "mean_glucose",
        "key": True,
        "real_n": 40,
        "synthetic_n": 40,
        "real_p10": 90.0,
        "real_median": 100.0,
        "real_p90": 110.0,
        "synthetic_p10": 90.0,
        "synthetic_median": 100.0,
        "synthetic_p90": 110.0,
    }
    row.update(overrides)
    return row


def test_generator_registry_exposes_the_uva_padova_backend() -> None:
    assert available_generators() == (DEFAULT_GENERATOR,)
    backend = get_generator(DEFAULT_GENERATOR)
    assert backend.load_config(None) == Tuning()


def test_cohort_distance_is_zero_on_a_match_and_weights_gate_metrics() -> None:
    assert cohort_distance([_distance_row()]) == 0.0
    # Width of the real band is 20, so a median 80 mg/dL high is 4 widths.
    key = _distance_row(synthetic_median=180.0)
    context = _distance_row(metric="tar_180", key=False)
    assert cohort_distance([key, context]) == pytest.approx(4.0 / 1.5)
    assert cohort_distance([_distance_row(synthetic_median=float("nan"))]) == pytest.approx(3.0)
    assert cohort_distance([_distance_row(real_n=0)]) == float("inf")


def test_perturb_keeps_ranges_ordered_and_inside_their_bounds() -> None:
    rng = np.random.default_rng(7)
    current = Tuning()
    moved_something = False
    for _ in range(40):
        before = current.to_json()
        current, names = perturb_tuning(current, rng, 1.0)
        assert 1 <= len(names) <= 3
        assert len(set(names)) == len(names)
        after = current.to_json()
        for key, value in before.items():
            if key not in names:
                assert after[key] == value
            elif after[key] != value:
                moved_something = True
        assert 0.0 <= current.loop_fraction <= 1.0
        assert 0.4 <= current.basal_factor[0] <= current.basal_factor[1] <= 1.5
        assert 0.02 <= current.carb_count_sigma[0] <= current.carb_count_sigma[1] <= 0.9
        assert 0.0 <= current.miss_bolus_prob[0] <= current.miss_bolus_prob[1] <= 0.7
        assert -30.0 <= current.bolus_delay_minutes[0] <= current.bolus_delay_minutes[1] <= 60.0
        assert 0.25 <= current.meal_scale[0] <= current.meal_scale[1] <= 2.0
        assert 140.0 <= current.correction_threshold[0] <= current.correction_threshold[1] <= 380.0
        assert 90.0 <= current.loop_target[0] <= current.loop_target[1] <= 190.0
        assert 1.5 <= current.loop_max_basal_multiple <= 5.0
        assert 0.0 <= current.jitter_sigma <= 0.4
        assert 0.1 <= current.log_prob[0] <= current.log_prob[1] <= 1.0
        assert 0.3 <= current.dose_factor[0] <= current.dose_factor[1] <= 1.3
        assert 0.0 <= current.autobolus_fraction <= 1.0
        assert 0.05 <= current.autobolus_share[0] <= current.autobolus_share[1] <= 0.8
        assert 0.0 <= current.snack_prob[0] <= current.snack_prob[1] <= 1.0
        assert 0.05 <= current.meal_size_sigma <= 0.6
        assert 0.25 <= current.gut_scale <= 1.5
        assert 0.0 <= current.egp_circadian <= 0.8
        assert 0.0 <= current.microbolus_quantum <= 3.0
        assert 0.0 <= current.microbolus_share <= 1.0
        assert 0.0 <= current.microbolus_fraction <= 1.0
    assert moved_something


def test_gap_fill_stops_at_the_segment_boundary_and_matches_the_old_rule() -> None:
    start = datetime(2024, 1, 1)

    def rows(user: str, points: list[tuple[int, float, float, float, float]]) -> list[dict[str, object]]:
        out = []
        for minute, glucose, basal, bolus, carbs in points:
            out.append({
                "unique_id": user + ":0",
                "user_id": user,
                "ds": start + timedelta(minutes=minute),
                "glucose": glucose,
                "basal": basal,
                "bolus": bolus,
                "carbs": carbs,
            })
        return out

    frame = pl.DataFrame(
        rows("a", [
            (0, 100.0, float("nan"), 0.0, float("nan")),
            (5, float("nan"), 1.2, float("nan"), 15.0),
            (15, 130.0, 2.0, 0.5, 0.0),
        ])
        + rows("b", [
            (0, float("nan"), 3.0, 0.0, 0.0),
            (5, 80.0, float("nan"), 1.0, 0.0),
        ])
    )
    filled = {user: values for user, *values in gap_free_segments(frame)}
    glucose_a, observed_a, basal_a, bolus_a, carbs_a = filled["a"]
    assert observed_a.tolist() == [True, False, False, True]
    assert glucose_a.tolist() == pytest.approx([100.0, 100.0, 100.0, 130.0])
    assert basal_a.tolist() == pytest.approx([1.2, 1.2, 1.2, 2.0])
    assert bolus_a.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.5])
    assert carbs_a.tolist() == pytest.approx([0.0, 15.0, 0.0, 0.0])
    glucose_b, observed_b, basal_b, bolus_b, _carbs_b = filled["b"]
    assert observed_b.tolist() == [False, True]
    assert glucose_b.tolist() == pytest.approx([80.0, 80.0])
    assert basal_b.tolist() == pytest.approx([3.0, 3.0])
    assert bolus_b.tolist() == pytest.approx([0.0, 1.0])


def test_best_epoch_row_uses_the_lowest_mard(tmp_path: Path) -> None:
    path = tmp_path / "epoch_metrics.csv"
    path.write_text(
        "epoch,val_mard,val_mard_60min\n1,10.5,12.0\n2,,11.0\n3,9.0,11.0\n4,9.0,10.0\n",
        encoding="utf-8",
    )
    row = best_epoch_row(path)
    assert row["epochs"] == 3
    assert row["best_epoch"] == 3
    assert row["val_mard"] == pytest.approx(9.0)
    assert row["val_mard_60min"] == pytest.approx(11.0)
    assert row["val_mard_epoch1"] == pytest.approx(10.5)
    assert row["val_mard_epoch2"] == pytest.approx(9.0)


def _people_parquet(path: Path, n_people: int, n_rows: int, *, shift: float = 0.0, meals: bool = False) -> None:
    frames = []
    start = datetime(2024, 6, 1)
    for person in range(n_people):
        glucose = 140.0 + shift + 15.0 * np.sin(np.linspace(0, 8.0, n_rows) + person)
        bolus = np.zeros(n_rows)
        carbs = np.zeros(n_rows)
        if meals:
            for meal in range(20, n_rows - 30, 72):
                carbs[meal] = 40.0
                bolus[meal] = 4.0
                glucose[meal:meal + 20] += 50.0
        frames.append(pl.DataFrame({
            "CGM": glucose,
            "id": [f"p{person:02d}"] * n_rows,
            "date": [start + timedelta(minutes=5 * i) for i in range(n_rows)],
            "basal": np.full(n_rows, 0.05),
            "bolus": bolus,
            "carbs": carbs,
            "source_file": ["sim"] * n_rows,
        }))
    pl.concat(frames).write_parquet(path)


def _manifest_for(parquet: Path, directory: Path) -> Path:
    path = directory / "manifest.json"
    write_manifest(build_manifest(parquet), path)
    return path


def test_shrink_manifest_keeps_other_roles_and_a_valid_hash(tmp_path: Path) -> None:
    parquet = tmp_path / "people.parquet"
    _people_parquet(parquet, n_people=12, n_rows=48)
    manifest = load_manifest(_manifest_for(parquet, tmp_path))
    fit = subjects_with_role(manifest, "fit")
    held = [e["subject_id"] for e in manifest["subjects"] if e["role"] != "fit"]
    assert held
    derived = shrink_manifest(manifest, fraction=0.25, seed=3)
    assert derived["totals"]["fit"] == max(1, int(round(len(fit) * 0.25)))
    kept_ids = {e["subject_id"] for e in derived["subjects"]}
    assert set(held).issubset(kept_ids)
    assert shrink_manifest(manifest, fraction=0.25, seed=3)["content_hash"] == derived["content_hash"]
    out = tmp_path / "low.json"
    out.write_text(json.dumps(derived), encoding="utf-8")
    assert load_manifest(out)["content_hash"] == derived["content_hash"]
    with pytest.raises(ValueError):
        shrink_manifest(manifest, fraction=0.0, seed=1)


def test_default_workers_leaves_two_cores_free() -> None:
    assert DEFAULT_WORKERS == max(1, (os.cpu_count() or 2) - 2)


def test_in_memory_metrics_match_the_parquet_the_gate_reads(tmp_path: Path) -> None:
    n = 300
    start = datetime(2024, 1, 1)
    frames = []
    for person, level in (("sim00000", 120.0), ("sim00001", 160.0)):
        frames.append(pl.DataFrame({
            "CGM": level + np.sin(np.linspace(0.0, 8.0, n)),
            "id": [person] * n,
            "date": [start + timedelta(minutes=5 * i) for i in range(n)],
            "basal": np.full(n, 0.05),
            "bolus": np.zeros(n),
            "carbs": np.zeros(n),
            "source_file": ["SIM-simglucose"] * n,
        }))
    frame = pl.concat(frames)
    path = tmp_path / "cohort.parquet"
    frame.write_parquet(path)
    direct = sorted(metrics_from_cohort(frame), key=lambda row: row["mean_glucose"])
    loaded = sorted(metrics_of(path, None), key=lambda row: row["mean_glucose"])
    assert len(direct) == len(loaded) == 2
    for left, right in zip(direct, loaded):
        for key in ("mean_glucose", "cv", "tdd", "basal_share", "tir_70_180"):
            assert left[key] == pytest.approx(right[key])


def test_cli_help_lists_the_six_commands() -> None:
    from typer.testing import CliRunner

    from cli import app

    result = CliRunner().invoke(app, ["synthetic", "--help"])
    assert result.exit_code == 0, result.output
    for name in ("generate", "realism", "tune", "features", "report", "lowdata-manifest"):
        assert name in result.stdout


def test_realism_command_exits_with_the_gate(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from synthetic.cli import app

    parquet = tmp_path / "cohort.parquet"
    _people_parquet(parquet, n_people=2, n_rows=576, meals=True)
    manifest = _manifest_for(parquet, tmp_path)
    passed = CliRunner().invoke(app, [
        "realism", "--synthetic", str(parquet), "--train", str(parquet),
        "--manifest", str(manifest), "--tag", "unit", "--out-dir", str(tmp_path), "--real-people", "10",
    ])
    assert passed.exit_code == 0
    assert "passed" in (tmp_path / "REALISM_unit.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "REALISM_unit.json").read_text(encoding="utf-8"))["passed"] is True

    shifted = tmp_path / "shifted.parquet"
    pl.read_parquet(parquet).with_columns((pl.col("CGM") + 80.0).alias("CGM")).write_parquet(shifted)
    failed = CliRunner().invoke(app, [
        "realism", "--synthetic", str(shifted), "--train", str(parquet),
        "--manifest", str(manifest), "--tag", "shift", "--out-dir", str(tmp_path),
    ])
    assert failed.exit_code == 3
    assert json.loads((tmp_path / "REALISM_shift.json").read_text(encoding="utf-8"))["passed"] is False


def test_realism_rejects_a_missing_file_and_a_bad_tag(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from synthetic.cli import app

    runner = CliRunner()
    missing = runner.invoke(app, ["realism", "--synthetic", str(tmp_path / "nope.parquet"), "--tag", "x"])
    assert missing.exit_code == 1
    assert "file not found" in missing.stderr.lower() or "file not found" in missing.output.lower()
    bad_tag = runner.invoke(app, [
        "realism", "--synthetic", str(tmp_path / "nope.parquet"), "--tag", "../escape",
    ])
    assert bad_tag.exit_code != 0


def test_report_command_pairs_an_arm_with_its_control(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from synthetic.cli import app

    def write_epochs(path: Path, mard: float, when: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "epoch,val_mard,val_mard_60min\n"
            f"1,{mard + 1:.3f},{mard + 2:.3f}\n"
            f"2,{mard:.3f},{mard + 0.5:.3f}\n",
            encoding="utf-8",
        )
        os.utime(path, (when, when))

    runs = tmp_path / "runs"
    write_epochs(runs / "A" / "old" / "epoch_metrics.csv", 20.0, 1_700_000_000)
    write_epochs(runs / "A" / "new" / "epoch_metrics.csv", 10.0, 1_700_000_100)
    write_epochs(runs / "B" / "only" / "epoch_metrics.csv", 9.0, 1_700_000_200)
    result = CliRunner().invoke(app, [
        "report", "--tag", "unit", "--runs", str(runs), "--arms", "A,B:A,missing",
        "--out-dir", str(tmp_path),
    ])
    assert result.exit_code == 0
    text = (tmp_path / "SMOKE_unit.md").read_text(encoding="utf-8")
    assert "| A | 2 | 2 | 10.000 |" in text
    assert "| B | 2 | 2 | 9.000 |" in text
    assert "-1.000" in text
    assert "no run found" in text


def test_lowdata_command_rejects_a_zero_fraction(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from synthetic.cli import app

    parquet = tmp_path / "people.parquet"
    _people_parquet(parquet, n_people=12, n_rows=48)
    manifest = _manifest_for(parquet, tmp_path)
    runner = CliRunner()
    bad = runner.invoke(app, [
        "lowdata-manifest", "--manifest", str(manifest), "--fraction", "0", "--out", str(tmp_path / "out.json"),
    ])
    assert bad.exit_code != 0
    good = runner.invoke(app, [
        "lowdata-manifest", "--manifest", str(manifest), "--fraction", "0.25", "--seed", "3",
        "--out", str(tmp_path / "out.json"),
    ])
    assert good.exit_code == 0
    loaded = load_manifest(tmp_path / "out.json")
    assert loaded["low_data"]["fit_fraction"] == 0.25
    assert loaded["totals"]["fit"] >= 1


def test_features_command_writes_a_comparison(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    from typer.testing import CliRunner

    from synthetic.cli import app

    parquet = tmp_path / "people.parquet"
    _people_parquet(parquet, n_people=10, n_rows=864)
    manifest = _manifest_for(parquet, tmp_path)
    result = CliRunner().invoke(app, [
        "features", "--tag", "unit", "--train", str(parquet), "--manifest", str(manifest),
        "--fit-people", "20", "--new-people", "5", "--stride", "12", "--trees", "15", "--threads", "1",
        "--out-dir", str(tmp_path),
    ])
    assert result.exit_code == 0, result.output
    summary = json.loads((tmp_path / "FEATURES_unit.json").read_text(encoding="utf-8"))
    assert summary["windows_train"] > 0
    assert summary["windows_eval"] > 0
    assert set(summary["variants"]) == {"raw", "model", "projection"}


def test_generate_command_writes_a_metabonet_parquet(tmp_path: Path) -> None:
    pytest.importorskip("simglucose")
    from typer.testing import CliRunner

    from synthetic.cli import app

    out = tmp_path / "one.parquet"
    result = CliRunner().invoke(app, [
        "generate", "--out", str(out), "--people", "1", "--days", "1", "--workers", "1", "--seed", "1",
    ])
    assert result.exit_code == 0, result.output
    table = pl.read_parquet(out)
    assert table.height > 200
    assert table["id"][0] == "sim00000"
    assert table["source_file"][0] == "SIM-simglucose"
    assert set(table.columns) >= {"CGM", "id", "date", "basal", "bolus", "carbs", "source_file"}
    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["rows"] == table.height
    assert meta["parquet_sha256"]
