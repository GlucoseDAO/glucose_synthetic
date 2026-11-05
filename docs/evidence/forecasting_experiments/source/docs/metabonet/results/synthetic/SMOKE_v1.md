# Smoke arms `v1`: validation on the screen's tuning people

Per-epoch numbers from each run's own `epoch_metrics.csv`, at the epoch with the lowest mean MARD over the run's forecast steps. A run with the default head forecasts 12 steps (5 to 60 minutes); `val MARD, 60 min` is the board's horizon. These are validation numbers on the manifest's `tune_known` and `tune_new` people, never test scores. A difference under about 0.03 is not a result. The epoch-1 and epoch-2 columns show how fast an arm learns, which a pretrained start can change even when the final number does not.

| arm | epochs run | best epoch | val MARD | val MARD, 60 min | epoch 1 | epoch 2 | control | difference from control |
|---|---|---|---|---|---|---|---|---|
| A | 6 | 6 | 10.295 | 17.300 | 10.736 | 10.371 |  |  |
| B1 | 6 | 6 | 10.293 | 17.310 | 10.610 | 10.325 | A | -0.002 |
