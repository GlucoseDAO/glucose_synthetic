# Milestone 9 physiological review test

**Two checkpoints only:** default one-day KronLSTM (R.119 scratch) and the synthetic pretrain (R.120) selected for its strongest directional-response result among the evaluated one-day synthetic checkpoints.

All 3,013 matched origins from 88 people use 24 hours of history, no future values, and a fresh recurrent state at every origin.

**Directional-response checks: 2/4 default versus 4/4 synthetic.**

| Physiological measure | Default KronLSTM | Synthetic pretrain |
|---|---:|---:|
| Carbohydrates at origin: correct-sign forecasts at 120 min | 78.1% | 83.1% |
| Carbohydrates 30 minutes earlier: correct-sign forecasts at 120 min | 80.6% | 94.6% |
| Insulin at origin: correct-sign forecasts at 120 min | 75.3% | 89.6% |
| Insulin 30 minutes earlier: correct-sign forecasts at 120 min | 87.7% | 97.8% |

Dose monotonicity: 4/4 default, 3/4 synthetic. Forecast MARD: 19.246% default, 23.001% synthetic. The demonstrated benefit is selected treatment-response consistency; lower forecasting error is not claimed.

The directional check uses a 60 g meal or 6 U bolus. Sign passes require the expected mean direction and at least 80% correct-sign origins at 120 minutes; meals also require a positive mean at 60 minutes. Dose tests use 30/60/90 g carbohydrates and 3/6/9 U insulin. All four routes and dose outcomes are retained.

![Two-checkpoint physiological responses](responses.png)

This known-person monitoring benchmark is not an untouched clinical validation. Early response artifacts remain; passing endpoint checks does not certify the entire trajectory. The selected synthetic checkpoint uses ordinary forecast loss, not physiological consistency loss.

Run from the prepared repository environment:

```powershell
uv run --group kronlstm-windows python scripts/review_physiology.py
```

[Full technical report](../../research/SYNTHETIC_MODELING.md). Raw predictions stay outside Git.
