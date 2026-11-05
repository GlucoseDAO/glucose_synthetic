# UVA/Padova S2008 experiments

These modules inspect the `simglucose` UVA/Padova S2008 backend. Their parameter
sweeps and capacity conclusions do not automatically apply to another generator.

The realism-first yearly delivery uses `synthetic.yearly_corpus` and the optional
compiled derivative/RK4 acceleration in `compiled_callback.py`. Its two Padova
files contain 24,229,440 retained rows, including 199 complete yearly histories.
See [the delivery report](../../../synthetic/YEARLY_INTERMEDIATE_DATASETS.md)
for solver checks, filtering, shared templates and all four dataset paths.

Run them as modules from the repository root, for example:

`uv run python -m synthetic.uva_padova.long_stay_probe --help`
