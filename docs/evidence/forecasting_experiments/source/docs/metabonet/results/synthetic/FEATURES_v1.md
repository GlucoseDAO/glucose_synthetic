# Feature benefit check `v1`

80 new people (`tune_new`, 201,445 forecast origins at stride 24); trees fitted on 120 `fit` people (230,781 origins). LightGBM, 400 trees, objective L1 on the change from the current glucose, weighted by 1/glucose so it minimises MARD; one seed, so a difference under about 0.03 MARD is not a result. Every figure is a MARD in per cent.

| features | 30 min | 60 min | 90 min | 120 min | mean | mean minus raw (95% CI over people) | share of bootstrap draws below zero |
|---|---|---|---|---|---|---|---|
| persistence (current glucose carried forward) | 13.95 | 22.80 | 28.78 | 32.90 | 24.61 | | |
| raw history | 10.94 | 18.21 | 22.46 | 24.83 | 19.11 |  |  |
| raw + model channels (past-aligned) | 10.93 | 18.18 | 22.42 | 24.80 | 19.08 | -0.025 (-0.041, -0.008) | 0.999 |
| raw + model channels + projected effect of logged doses | 10.93 | 18.18 | 22.42 | 24.80 | 19.08 | -0.032 (-0.059, -0.008) | 0.999 |

Computed in 1016 s on 4 threads; manifest hash `a9f1c6b53bf8cae1`.
