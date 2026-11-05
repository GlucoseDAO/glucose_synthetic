"""The ``metabonet train --model citras`` path — scalers, registration, pinning.

The standalone loop in ``citras/finetune.py`` has tests; the path that actually
writes a leaderboard row had none, and three defects lived in the gap. Each test
here states a contract the recorded path is supposed to honour:

* the persisted scalers are the ones training used (otherwise ``submit`` feeds the
  model something it never saw),
* a finished run can be identified and loaded back,
* the weights a run is reloaded with are the weights it was trained on.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from citras.citras_spec import CITRAS_SPEC, identity_scaler
from sugar_one.train_sugar_one import build_datasets

MGDL = np.array([[40.0], [120.0], [400.0]])


def _frame(n_users: int = 3, n_rows: int = 64) -> pl.DataFrame:
    """A canonical frame shaped like the one the trainer receives."""
    t0 = datetime(2024, 1, 1)
    rows: list[dict[str, Any]] = []
    for u in range(n_users):
        for i in range(n_rows):
            rows.append(
                {
                    "unique_id": f"AZT1D:{u}",
                    "ds": t0 + timedelta(minutes=5 * i),
                    "glucose": 90.0 + 3.0 * u + 0.5 * i,
                    "basal": 1.0 / 12.0,
                    "bolus": 0.0,
                    "carbs": 0.0,
                    "study_group": "AZT1D",
                }
            )
    return pl.DataFrame(rows)


def _build(df: pl.DataFrame, **kwargs: Any):
    return build_datasets(df, df.clear(), df.clear(), 16, 4, **kwargs)


def test_persisted_scalers_are_the_scalers_training_used() -> None:
    """The sidecar must describe the transform the model was actually fitted under.

    ``submit`` applies ``scalers.json`` at inference. If training scaled glucose
    into [0, 1] while the sidecar says identity, inference hands the model raw
    mg/dL and inverse-transforms with identity -- a silent unit mismatch, not an
    error. This is the contract, independent of which of the two is right.
    """
    train_ds, _, _ = _build(_frame(), family_spec=CITRAS_SPEC)
    persisted = CITRAS_SPEC.extract_scalers(train_ds)
    np.testing.assert_allclose(
        persisted["glucose"].transform(MGDL),
        train_ds.scaler_glucose.transform(MGDL),
        err_msg="scalers.json does not describe the transform training applied",
    )


def test_citras_windows_reach_the_model_in_mgdl() -> None:
    """CITRAS-FM normalises its own context, so it must see raw mg/dL.

    ``CausalPatchScaler`` re-normalises per context, so a global rescale is not
    obviously fatal -- but the covariate channels and the loss scale do not
    cancel, and the spec's own docstring promises raw values. Assert the promise.
    """
    train_ds, _, _ = _build(_frame(), family_spec=CITRAS_SPEC)
    x, _ = train_ds[0]
    glucose = np.asarray(x)[:, 0]
    assert glucose.max() > 2.0, (
        f"glucose reaching CITRAS peaks at {glucose.max():.3f}; it was scaled, "
        "but the spec documents raw mg/dL"
    )


def test_other_families_still_fit_their_scalers() -> None:
    """The identity path is CITRAS-specific; it must not leak into SugarOne."""
    train_ds, _, _ = _build(_frame())
    x, _ = train_ds[0]
    glucose = np.asarray(x)[:, 0]
    assert glucose.max() <= 1.0 + 1e-6, "SugarOne's windows should still be scaled"


def test_identity_scaler_is_identity() -> None:
    np.testing.assert_allclose(identity_scaler().transform(MGDL), MGDL)


def test_citras_family_resolves_by_name() -> None:
    from common.model_spec import get_family_spec

    assert get_family_spec("citras").kind == "citras"


def test_citras_detected_from_its_own_tuning_meta(tmp_path: Path) -> None:
    """``--model-type auto`` must recognise what ``train`` wrote."""
    from common.model_spec import detect_family_kind

    # What src/metabonet/train.py records for this family.
    meta = {"model_type": "citras", "citras_base_model": "hitachi-nlp/citras-fm"}
    assert detect_family_kind(meta, {}) == "citras"


def test_recorded_path_pins_the_weights_revision() -> None:
    """An unpinned reload is a different model than the one that was scored."""
    from citras.predictor import DEFAULT_CITRAS_REVISION
    from metabonet.train import default_citras_revision

    assert default_citras_revision() == DEFAULT_CITRAS_REVISION
    assert len(default_citras_revision()) == 40, "expected a full commit sha"


def test_frozen_adapt_trains_only_the_head() -> None:
    """``frozen`` is the floor-of-adaptation arm; if it also trains attention it
    is not a floor, and the wave-2 slot measuring it answers a different question.
    """
    from citras.adapt import trainable_parameter_names

    names = [
        "backbone.encoder.layers.0.attention.query_projection.weight",
        "backbone.encoder.layers.0.attention.out_projection.weight",
        "backbone.encoder.layers.0.ffn.fc_gate.weight",
        "backbone.head.quantile_head.weight",
    ]
    trainable = trainable_parameter_names(names, adapt="frozen")
    assert trainable == ["backbone.head.quantile_head.weight"]


@pytest.mark.parametrize("adapt", ["full", "lora", "frozen"])
def test_adapt_modes_are_accepted_by_the_cli(adapt: str) -> None:
    from citras.adapt import CITRAS_ADAPT_MODES

    assert adapt in CITRAS_ADAPT_MODES


def test_cli_default_is_a_real_adapt_mode() -> None:
    """``metabonet.train`` cannot import ``citras.adapt`` at module level.

    Any ``citras`` submodule import runs ``citras/__init__``, which reaches
    ``common.fm`` -> ``common.data.metabonet``.
    The cycle only closes when the process enters through ``common.fm``, so it
    survives the whole test suite and kills a SLURM job twelve seconds in --
    measured, job 5792906. The CLI therefore carries a bare string, and this test
    is what keeps the two from drifting.
    """
    from citras.adapt import CITRAS_ADAPT_MODES
    from metabonet.train import CITRAS_ADAPT_DEFAULT

    assert CITRAS_ADAPT_DEFAULT in CITRAS_ADAPT_MODES


def test_entering_through_common_fm_does_not_deadlock_imports() -> None:
    """The weights manifest and the trainer must import in either order."""
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-c", "import common.fm.weights; import metabonet.train"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
