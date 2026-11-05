# Smoke arms `low`: validation on the screen's tuning people

Per-epoch numbers from each run's own `epoch_metrics.csv`, at the epoch with the lowest mean MARD over the run's forecast steps. A run with the default head forecasts 12 steps (5 to 60 minutes); `val MARD, 60 min` is the board's horizon. These are validation numbers on the manifest's `tune_known` and `tune_new` people, never test scores. A difference under about 0.03 is not a result. The epoch-1 and epoch-2 columns show how fast an arm learns, which a pretrained start can change even when the final number does not.

| arm | epochs run | best epoch | val MARD | val MARD, 60 min | epoch 1 | epoch 2 | control | difference from control |
|---|---|---|---|---|---|---|---|---|
| LA_s1 | 4 | 1 | 10.688 | 18.110 | 10.688 | 10.829 |  |  |
| LB_s1 | 4 | 1 | 10.654 | 18.050 | 10.654 | 10.734 | LA_s1 | -0.034 |
| LA_s2 | 4 | 3 | 10.598 | 17.610 | 10.833 | 11.278 |  |  |
| LB_s2 | 6 | 4 | 10.705 | 18.090 | 11.075 | 11.065 | LA_s2 | +0.107 |
| LA_s3 | 4 | 3 | 10.462 | 17.350 | 11.009 | 10.520 |  |  |
| LB_s3 | 5 | 3 | 10.471 | 17.470 | 11.041 | 10.473 | LA_s3 | +0.009 |

Across the 3 paired comparisons above, the mean difference is +0.027 and 1 of 3 favour the arm over its control (negative is better).
