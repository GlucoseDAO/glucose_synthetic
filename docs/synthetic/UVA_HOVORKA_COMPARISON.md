# UVA/Padova versus extended Hovorka: realism, useful volume and direction

Date: 2026-10-29. Decision aid based on the existing experiments; no new model
was generated for this comparison. **Keep extended Hovorka as the primary
development backbone for a bounded next milestone, with UVA/Padova as the
control. Neither currently supports a train-sized useful-data claim.**

Subsequent checkpoint: the Hovorka V4 food/life-process experiment did not
improve the overall result and was not promoted. V3 remains the comparison
baseline; see [V4 results](hovorka_hybrid/LIFE_PROCESS_RESULTS.md).

## Scope of a fair comparison

“UVA/Padova” below means our open **S2008/simglucose V5 configuration**, with V4
and V6 evidence where relevant. It does not mean all later UVA/Padova releases.
“Hovorka” means our **extended py-mgipsim hybrid V3**, not the earlier failed
finite-ABC/drift pilot.

These are not head-to-head tests. UVA used older real reference bands and
smaller V5 cohorts; Hovorka uses a 64-person, treatment-complete T1 development
reference and stricter numerical/shape checks. The reference people and time
windows differ. In particular, absence of a UVA shape/numerical audit does not
mean it passes the Hovorka audit.

| Aspect | UVA/Padova S2008 V5 | Extended Hovorka hybrid V3 |
|---|---|---|
| Broad nine-metric realism gate | 9/9 on 16 people × 36 days, also 9/9 on the separate eight-person long probe | 8/9 in both 80-record × 60-day calendars; five-minute change narrowly fails |
| Within-person daily-mean SD | 15.8 mg/dL in the short probe; 17.77 in the long probe, versus 20.91 real: about 76–85% | 18.31–18.52 versus 21.14 real: about 87–88% |
| Between-person daily-mean SD | 21.0 in the short probe versus about 21 real; only 10.78 in the eight-person long probe. Small-sample population validation remains weak | 26.29–26.48 versus 25.55 real; substantially improved from V2's 36.29–39.40 |
| Glucose dynamics and tails | Better current broad marginal fit. V5 long-probe CV was 34.78%, near the older real median; hypoglycemia and other distributions still have gaps | CV 28–29% versus 34.5 real; too little low/high-glucose exposure; full-day shape mismatch persists |
| Slow/context variation | Has day-to-day demand, site changes, illness/exercise stand-ins and cycles. These improved variation but are not independently established causes | No physiological drift or exercise yet. Improvement mostly comes from joint body/therapy/response fitting and variable food budgets |
| Duration evidence | Eight people × 110 days; about 30 days retained as a conservative planning convention. V6's four-person year failed realism | Main test is 60 continuous scored days; three separate event calendars are not a 180-day continuous stay |
| Population support | 30 packaged bodies; about 120–180 coarse body-policy cells in the existing planning grid | 20 templates, 16 empirical clinical profiles; 96 proposed pairings, 80 selected, 61 pass two calendars and 56 pass a third |
| Numerical qualification | Not audited across the population under the same comprehensive hidden-state/repair/clipping rules | Explicit checks; 56/80 original records survive all three calendars, and one clinical profile loses all survivors |
| Full-day shape coverage | Not measured with the same balanced JEPA/two-sided protocol | Exploratory coverage proxy about 64%; visibly shifted window shapes. The encoder has source-family overlap and removes absolute level/scale |
| Forecasting utility | Old W41 pretraining did not demonstrate a gain; that used an earlier generator and a pretrained forecaster, not a decisive V5 scratch-model test | Not tested yet; realism/coverage failures prevent treating output as qualified pretraining data |

Sources: [UVA V5/V6 probes](LONG_STAY.md),
[long V5 measurements](LONG_STAY_PROBE.json),
[V4 distribution details](DISTRIBUTION.md),
[W41 utility evidence](README.md),
[Hovorka V3](hovorka_hybrid/JOINT_POPULATION_RESULTS.md).

The practical reading is: **UVA currently leads on broad marginal realism;
Hovorka now has stronger measured hierarchy on a larger test and a more explicit
population-qualification process.** We have not established which core is better
under identical conditions. Hovorka's harder audit also reveals failures that
may exist but remain unmeasured in UVA.

## Volume relative to the training file

The actual file is `data/input/metabonet/train.parquet`: **132,772,529 rows**.
At five-minute cadence, a complete day contains 288 rows. The numbers below
compare one calendar per configuration, keeping qualification replicates out of
the headline volume. Replicate calendars may add training value, but that value
has not been established here.

| Basis for counting | Candidate rows | Share of train.parquet | What the number means |
|---|---:|---:|---|
| UVA: 30 packaged bodies × 30 days | 259,200 | 0.20% | Conservative body-only planning count; does not include distinct treatment-policy contexts |
| UVA: 120–180 body-policy cells × 30 days | 1,036,800–1,555,200 | 0.78–1.17% | Existing engineering planning range; not every cell has independently passed a full audit |
| Hovorka: all 80 V3 configurations × 60 days | 1,382,400 | 1.04% | Attempted pool; includes computational failures |
| Hovorka: 61 configurations passing two calendars × 60 days | 1,054,080 | 0.79% | Computationally passing candidate volume, before the independent third calendar |
| Hovorka: 56 passing three calendars × 60 days | 967,680 | 0.73% | Stronger numerical evidence, but surviving configurations represent only 15 of 16 clinical profiles |

**My current conditional planning budget for an initial useful-data experiment**
is about **1.0–1.6 million UVA body-policy rows**, or **0.48–0.97 million Hovorka
rows** from its current surviving bank. The latter assumes 56 configurations
and a cautious 30–60-day experimental horizon: **0.36–0.73% of the real file**.
These are budgets to test *after remaining quality issues are resolved*, not
measurements that this many rows are already useful, quality-adjusted effective
sample counts, confidence intervals or theoretical capacity ceilings.

For UVA, the 30-day convention rests on a small prefix/tail study and a coarse
policy grid; the second-calendar test was not run. For Hovorka, 60-day numerical
survival does not establish 60 useful days of diverse realistic trajectories.
The lower 30-day Hovorka budget is deliberately conservative planning arithmetic,
not an experimentally inferred saturation point. The broader UVA range and the
Hovorka survivor count therefore must not be presented as equally validated
“useful data” estimates.

**Validated forecasting-useful volume is unknown for both.** Unknown is not
proof of zero value: a smaller, task-targeted corpus could help. It means we
cannot currently assign a defensible effective-row count. In particular, the
64% shape-coverage proxy is not a multiplier that converts Hovorka rows into
useful rows.

The older documents sometimes describe 14/30-day saturation as a ceiling. The
later [complexity report](MODEL_COMPLEXITY_AND_HYBRID_DESIGN.md) qualifies that:
a stationary distribution can still yield additional useful independent samples.
Row budgets remain conservative experiment limits until real-data learning
curves establish the value of added samples.

An eventual **5.18-million-row** rehearsal, about **3.90%** of the training file,
would correspond arithmetically to 200 qualified configurations × 90 days. It
is a possible next scale target, not a prediction that current models can
supply it. At 90 days, full row parity is 5,123 complete generated records;
those need not all be different biological identities, but their additional
coverage and training value must be demonstrated. Neither present library has
established that support. Matching four dynamic channels also does not recreate
all 37 columns of the real file.

## Direction and speed of development

| Documented checkpoint | Main improvement | Remaining lesson |
|---|---|---|
| Hovorka V1, Oct 27 | Stable fasting construction and causal feedback; feedback arm passed 4/9, within-person spread about 7.5–8.3 | The controller made data too uniform; treatment allocation was wrong |
| Hovorka V2, Oct 28 | Joint response/treatment calibration raised the gate to 8/9 and daily spread to 16.6–17.1 | Transferring fitted multipliers between templates distorted population spread; 25/32 passed both 45-day calendars |
| Hovorka V3, Oct 29 | Per-pairing robust fits corrected population spread to 26.3–26.5 and increased daily spread to 18.3–18.5; 56 records survive three 60-day calendars | Gate remains 8/9; full-day shapes and difficult clinical-context coverage remain unresolved |

This is meaningful early progress: nominal computationally passing volume per
calendar rose from V2's **324,000 to 967,680 rows**, almost threefold, while
population statistics improved. Numerical pass rates are not monotonically
improving: later experiments test more configurations, longer stays and more
calendars. The dated checkpoints are not measured full-time engineering days,
and we should not extrapolate them into a rate such as “132 million useful
rows in a few weeks.”

The latest main experiment takes roughly four minutes locally, including its
bounded candidate search and audit; computation is currently cheap enough for
iterative work. The limiting rate is obtaining new identifiable clinical/event
coverage and demonstrating forecasting value, not writing parquet rows.

## Keep Hovorka or change backbone?

**Continue Hovorka for one bounded milestone; keep UVA as a mandatory control
and fallback. I would not start another broad model search now.**

The strongest recent gains came from fixing joint calibration and treatment,
without adding organs or changing the underlying equation family. The remaining
failures include uncertain actual food behind sparse logs, simplified intraday
events, and lost clinical contexts. Another backbone will still need those
layers and broader calibration support. More equations or published parameter
values alone do not supply more useful data.

The next milestone should combine a richer food/logging and within-day process
with a **matched UVA/Hovorka comparison**: common real-person split, recording
length, observable inputs, policy/sensor assumptions where compatible, numerical
checks, conditional event responses and balanced day-shape coverage. Reusing
the calibration/evaluation harness across cores preserves the work if we switch.

Continue with Hovorka if it retains difficult clinical contexts, improves
full-day coverage without cosmetic noise, and its useful-data learning curve
eventually improves held-out T1 forecasts. Passing nine medians alone is not
the milestone. Once the quality gates clear, test a capped scratch-model pilot
with repeated-real/update-matched controls and the existing 0.03 MARD bar.

If adequately modeled inputs and therapy still leave systematic meal/correction
response or shape failures, or stable joint configurations cannot cover the
needed clinical contexts, make the core comparison the priority. A structurally
different core/module would then have a concrete problem to solve. Until that
evidence exists, restarting from another small fixed virtual-patient library
is unlikely to remove the main capacity bottleneck.

Later UVA/Padova versions are a legitimate benchmark direction, not disproven
by our S2008 results. S2017 introduced data-informed intraday sensitivity and
dawn/device updates, but its published validity extends to single-day scenarios,
not a demonstrated multi-month training corpus.
[Primary S2017 paper](https://pubmed.ncbi.nlm.nih.gov/29451021/).
Published comparisons among Hovorka, UVA and Sorensen also concern specific
simulated experiments; they do not establish useful corpus capacity.
[Primary comparison](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0257789).
