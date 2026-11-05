# py-mgipsim extended Hovorka experiments

The capacity report selects py-mgipsim's extended Hovorka model as the next
open, Python-first physiological prototype. This folder contains probes for
that model family. It is separate from the UVA/Padova generator because the
models, populations, licenses, and capacity conclusions are different.

The next fitted-population prototype is documented in [POSTERIOR.md](POSTERIOR.md).
Its joint finite-ABC posterior, 500-candidate challenge and paired 60-day audit
have run; the result remains a no-go for scaling. See
`docs/synthetic/HOVORKA_POSTERIOR_CAPACITY.md` for the primary result and fixed
drift-off ablation.

py-mgipsim is GPL-3.0 and is not vendored or imported by the glucose package.
The probe consumes an explicit checkout of the upstream repository. The
checkout used for a result must be recorded by commit.

Run the initial deterministic challenge probe from the repository root:

```text
uv run --with numba python -m synthetic.py_mgipsim.capacity_probe ^
  --upstream <path-to-py-mgipsim-checkout> ^
  --output docs/synthetic/PY_MGIPSIM_CAPACITY.json
```

The probe audits the 20 bundled parameter vectors and simulates matched
fasting, meal, insulin, and moderate-exercise challenges. It is a Stage-0
screen. It does not establish free-living realism, long-stay novelty, a
posterior virtual population, sensor realism, or forecasting utility.

The bounded free-living follow-up generates two 45-day calendars for all 20
patients (518,400 five-minute rows in total):

```text
uv run --with numba python -m synthetic.py_mgipsim.free_living_probe ^
  --upstream <path-to-py-mgipsim-checkout> ^
  --days 45 ^
  --output docs/synthetic/PY_MGIPSIM_FREE_LIVING.json
```

Its open-loop behavior and sensor layers are exploratory test fixtures. They
must not be described as validated parts of the upstream physiological model.
