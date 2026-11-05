# JEPA starting checkpoint

Competition starting point: 24 h lookback (`jepa-288`).

```
encoders/jepa-288/          encoder_best.pt
forecasters/sugar_jepa-288/ last_model.pt + scalers.json + config
```

Local 60-min scores vs live `test.parquet`: MARD 18.03%, DTS-A 68.9%, RMSE 32.57.

```bash
uv run glucose metabonet submit \
  --run-dir fixtures/jepa_zoo/forecasters/sugar_jepa-288 \
  --model-type sugar_jepa2 \
  --checkpoint fixtures/jepa_zoo/forecasters/sugar_jepa-288/last_model.pt \
  --test data/input/metabonet/test.parquet \
  --out data/output/metabonet/live_pred_60.parquet
```
