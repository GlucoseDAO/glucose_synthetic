# SugarOne

Glucose + basal + bolus + carbs. 3-way cross-attention with learnable softmax
mixing weights. Used as a MetaboNet starting model.

Prefer the competition trainer:

```bash
uv run glucose metabonet train --model sugar_one --train data/input/metabonet/train.parquet
```

Standalone (needs a SugarOne-ready CSV/parquet):

```bash
uv run python src/sugar_one/train_sugar_one.py --help
```

`--loss mse|dts_a`. Architecture: `sugar_one_model.py` (checkpoint-friendly).
