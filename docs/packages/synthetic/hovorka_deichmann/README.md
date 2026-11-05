# Hovorka-Deichmann experiments

This folder evaluates the experimental
[`dtu-mt-patient-generator`](https://github.com/federicomarra/dtu-mt-patient-generator)
implementation identified in the model-family audit. It combines a Hovorka
glucose-insulin core with the Deichmann exercise extension, Monte Carlo patient
sampling, behavior overlays, a sensor model, and patient rejection.

The upstream project is called through an explicit checkout and is not
vendored. Results record the exact commit. The upstream README states an MIT
license, although the evaluated checkout has no separate `LICENSE` file.

The bounded probe uses 10 accepted patients, two independent 14-day cohorts,
and 500 parameter-only candidate draws:

```text
uv run python -m synthetic.hovorka_deichmann.capacity_probe ^
  --upstream <path-to-dtu-mt-patient-generator> ^
  --output docs/synthetic/HOVORKA_DEICHMANN_CAPACITY.json
```

This is an engineering screen of an unvalidated 2026 implementation. It is not
evidence for the scientific validity of the Cambridge population method or the
published Deichmann exercise model outside their original validation scopes.
