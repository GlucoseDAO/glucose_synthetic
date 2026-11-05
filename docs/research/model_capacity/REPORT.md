# Measure Information Before Scaling Synthetic Glucose

**Verdict: the current open `simglucose`-based generator can write 132,772,529 numerically different rows, but it cannot produce that many rows of demonstrated realistic, distribution-matched, non-repetitive, forecast-useful information.** Its best evidence-backed ceiling is roughly **120–180 distinguishable body-policy cells × about 30 useful days = 1.04–1.56 million nominal five-minute rows**, or at most **1.17%** of the target. The target itself is 461,015.7 dense five-minute person-days, but rows are not independent observations: repeated stochastic meals, sensor noise, overlapping windows, or a second pass through a seasonal cycle can enlarge a file without enlarging physiological or forecasting support. The current generator is therefore suitable only for a capped pilot or targeted rare-event augmentation, not for a 132.8-million-row general-purpose corpus. A larger corpus is theoretically possible only with a calibrated virtual-population method, validated slow longitudinal states, realistic behavior/controller and sensor layers, and evidence that output coverage and real-person forecasting utility continue to grow. The recommended primary research route is **py-mgipsim/extended Hovorka plus Cambridge-style joint Bayesian e-cloning and day-to-day latent variability, screened with an OHSU-style acceptance pipeline**; the recommended benchmark is **licensed UVA/Padova S2017**. Neither this route nor any published simulator has already demonstrated realistic 90–365-day records for thousands of people at ML-corpus scale.

This report is the model-family and capacity decision surface. `docs/synthetic/PLAN.md`
remains authoritative for forecasting arms, controls, the past-only contract, and
the 0.03 MARD bar. Its status freeze adopts this report's cap on S2008 scaling.

## Prototype update: two Hovorka routes remain unqualified

Repository probes now cover the two accessible Hovorka implementations.

The bundled py-mgipsim population generated 518,400 evaluation rows across 20
patients and two 45-day calendars. It failed two of nine smoke metrics,
saturated by about 21–30 days, and 9/20 second calendars cleared the exploratory
point threshold after correcting unequal comparison sample sizes. Confidence
bounds and qualification remain unmeasured. Twenty bodies at 30 days give
172,800 nominal rows (0.13% of target), with no quality-adjusted capacity claim
([detailed result](../../synthetic/PY_MGIPSIM_CAPACITY.md)).

The experimental Hovorka-Deichmann generator has broader nominal Monte Carlo
priors and an explicit rejection pipeline, but its out-of-box cohort failed six
of nine smoke metrics. Two post-hoc tuning attempts reached eight of nine and
exposed a sensor-noise trade-off between coefficient of variation and
five-minute smoothness. The implementation has no real-data-fitted joint
posterior, no same-body calendar result, no measured 30-day horizon, and no
forecast-utility result. It is a plausible scaffold for the Cambridge-style
population study, not a qualified corpus engine
([detailed result](../../synthetic/HOVORKA_DEICHMANN_CAPACITY.md)).

These results narrow the primary route. More seeds or scalar realism tuning do
not address the bottleneck. The next expensive work, if pursued, is joint
posterior fitting and held-out population validation. Neither tested Hovorka
implementation supports generating a `train.parquet`-sized quality corpus in
its current state.

A 2026-10-27 finite joint-ABC posterior pilot attempted that next step using 16
calibration people, 512 prior particles and 64 disjoint audit people. It failed:
the daily-drift version passed 2/9 realism metrics and only 5/80 long-run numerical
checks in its first calendar. Turning drift off improved these to 4/9 and 63/80,
but between-person spread and held-out C2ST still failed. The posterior itself
was poorly supported (six failed calibration people; median ESS 1/32). This
qualifies neither the population nor train-size capacity; the full result is in
[HOVORKA_POSTERIOR_CAPACITY.md](../../synthetic/HOVORKA_POSTERIOR_CAPACITY.md).

A subsequent bounded screen of alternative mathematical models is recorded in
[MECHANISTIC_MODEL_SCREENS.md](../../synthetic/MECHANISTIC_MODEL_SCREENS.md).
ReplayBG's exploratory free-calendar pilot passed 5/9 realism medians but had
only 23% of the real within-person daily-mean spread; its finite fits had not
converged. Roy–Parker exercise and fatty-acid modules, E-DES gastric absorption,
and the Wang delay core have numerical component probes, not evidence of an
independently qualified corpus. Sorensen and AIDA whole-model population tests
remain outstanding. The shortlist now prioritizes learning which mechanisms
can be validated and later combined, without scaling failed pilots.

## The measured ceiling is 1.56 million useful rows, not 132.8 million

The real target contains **132,772,529 rows, 1,183 IDs, 37 columns, and 461,015.7 row-equivalent five-minute person-days**. A stricter repository extraction retains **369,956 quality-filtered person-days**. The synthetic writer exposes only four varying dynamic channels—CGM, basal, bolus, and logged carbohydrate—while aggregate insulin, activity, demographic, device, study, and environmental fields in the real file are absent or null. Dense row parity would therefore not be information parity even if temporal diversity were solved ([current model audit](notes/current_model.md)).

The generator uses `simglucose` 0.2.11, an MIT-licensed Python implementation of the **2008 UVA/Padova model**, with **30 packaged parameter vectors: 10 adults, 10 adolescents, and 10 children** ([official repository](https://github.com/jxx123/simglucose); [PyPI package](https://pypi.org/project/simglucose/0.2.11/)). The original S2008 work described 300 virtual subjects, but the open package does not expose that complete population ([Kovatchev et al., 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2681269/); [Visentin et al., 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4074748/)). The repository expands the 30 bodies with six independent jitter directions, delivery mode, controller settings, meal and dosing behavior, sensor effects, illness/exercise stand-ins, infusion-site changes, an AR(1) insulin-need process, a 28-day cycle, and optional seasonal forcing. These are useful scenario axes, but they are not equivalent to independently calibrated metabolisms.

The measured evidence separates literal uniqueness from useful support:

| Capability | Measured result | Interpretation |
|---|---:|---|
| Fixed physiological bodies | 30 | Defensible metabolic identities; provenance as a representative subset of the original 300 is undocumented. |
| Empirically distinguishable grid | About 120–180 cells | Thirty bodies × two delivery modes × two or three coarse glucose/control strata; behavior adds policy coverage, not bodies. |
| v4 physiological jitter | Separation ratio 0.40 at σ≈0.10; 0.97 even at σ=0.25 | Configured jitter does not clear a different-meal-seed null and cannot be counted as new people. |
| v4 longitudinal horizon | About 14 days | Prefix-to-tail energy distance reached the same-user floor despite no exact duplicate traces. |
| v5 longitudinal horizon | Working cap about 30 days | Ratios to the repository floor were 1.346, 1.124, 1.046, 0.970, and 0.869 at 14, 30, 45, 60, and 90 days. |
| v6 annual horizon | Failed | Four-person year probe failed realism on TIR and meal rise; within-winter distance was already below the floor at 14 days. |
| Useful current capacity | 1,036,800–1,555,200 nominal rows | 120–180 cells × 30 days × 288; strict physiology-only accounting is 259,200 rows. |

These results come from the repository’s variability and long-stay probes ([variability report](../../synthetic/VARIABILITY.md); [v5 probe](../../synthetic/LONG_STAY_PROBE.json); [v6 probe](../../synthetic/LONG_STAY_SEASON.json)). The **1.56-million-row figure is an engineering ceiling supported by current measurements, not a theorem**: v5’s long run used only eight people, its short gate used 16, and the proposed second-calendar separation test was never run. That uncertainty could move the ceiling modestly in either direction; it cannot plausibly erase an approximately 85-fold user-count gap.

The exact arithmetic makes the gap explicit. If useful stays saturate at \(D\) days, raw-row parity requires

\[
N_{\text{qualified users}}\times D\times 288\ge132{,}772{,}529.
\]

This means **32,930 users at 14 days, 15,368 at 30 days, 5,123 at 90 days, 2,562 at 180 days, or 1,264 at 365 days**. Holding the evidenced grid at 180 cells would require **2,561.2 days per cell—about seven years**. The repository’s earlier long-stay table rounded several required user counts down; planning must use the ceilings above. More meal seeds or calendar starts cannot fill the shortfall unless same-cell runs are shown to be farther apart than independent halves of one stay.

Realism is also only partial. The 200-person v4 cohort passed the existing nine-metric gate, but that gate asks only whether each synthetic median lies within a broad real p10–p90 interval. It still showed important shape and tail gaps: synthetic boluses/day p90 was **8.3 versus 62.0 real**, mean glucose **144 versus 153 mg/dL**, TAR>250 **2.2% versus 5.7%**, carbohydrates/day **154 versus 119 g**, TBR<70 **3.9% versus 2.3%**, and mean absolute five-minute change **3.5 versus 4.1 mg/dL** ([v4 realism results](../../synthetic/REALISM_v4.json)). The v5 36-day run passed all nine metrics on only 16 people and improved within-person daily-mean SD from **8.0 to 15.8 mg/dL** against **20.9 real**, lag-1 from **−0.18 to 0.34** against **0.28 real**, and fortnight drift to **0.31** against **0.41 real**; its TAR>250 day-to-day spread was still only **53% of real**. The eight-person 110-day v5 probe passed the same broad gate but is not a 200-person audit. The v6 four-person year reached within-person SD **20.6** and lag-1 **0.25**, yet failed TIR 70–180 (**53.8% versus a 56.9% real floor**) and meal rise (**25.2 versus a 28 mg/dL floor**) ([long-stay report](../../synthetic/LONG_STAY.md)).

Forecasting utility is unproven rather than merely unmeasured. Past-aligned physiological channels improved a tree from **19.11 to 19.08 MARD**, a **0.025** gain below the predeclared 0.03 threshold. Synthetic pretraining followed by full-corpus CITRAS fine-tuning tied its control at **10.293 versus 10.295 overall validation MARD** and **17.31 versus 17.30 at 60 minutes**. On three 27-person real subsets, the synthetic start changed MARD by **−0.03, +0.11, and +0.01**, with only one draw improving; that experiment was confounded as a capacity test because CITRAS already had a large real-data pretraining history and the synthetic checkpoint was shallow ([W41 report](../../synthetic/README.md); [repository plan](../../synthetic/PLAN.md)). The correct conclusion is not that simulation can never help, but that **no measured current arm demonstrates a reproducible gain on untouched real people**.

## Effective output dimension, not parameter count, governs capacity

The model’s **13 ODE states** and numerous configuration variables are only weak hints about generative capacity. The states encode dynamic memory, but only subcutaneous glucose reaches the CGM observation; gut, plasma glucose, tissue glucose, plasma insulin, remote insulin action, liver insulin, and subcutaneous insulin states remain latent ([simglucose patient implementation](https://github.com/jxx123/simglucose/blob/master/simglucose/patient/t1dpatient.py); [Dalla Man et al., 2007](https://doi.org/10.1109/TBME.2007.893506)). Multiple parameters can compensate for each other, vanish at fasting initialization, or be suppressed by controller feedback. In the repository’s sweep, 40–50% changes to several absorption and insulin-action parameters remained at or below meal-seed noise, while loop-versus-injection policy separated outputs by 9.5 times that null. This is practical non-identifiability in the corpus’s observation scheme, not evidence that those physiological mechanisms are nonexistent.

Published identifiability work reaches the same conclusion. Structural identifiability asks whether perfect observations could distinguish parameters; practical identifiability asks whether actual noisy CGM and treatment histories do so. Control-oriented glucose models often identify only subsets or combinations of parameters, and adding free parameters can degrade precision rather than add recoverable physiology ([Moscoso-Vásquez et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6134618/); [Raue et al., 2009](https://academic.oup.com/bioinformatics/article/25/15/1923/213246)). A richer model is potentially more expressive, but its usable dimension is the rank and geometry of **observable intervention-response differences above real noise**, not the count of equations or knobs.

Five kinds of “dimension” must remain separate. The ODE has 13 state variables; the table contains 30 fixed joint patient vectors; the repository jitters six independent directions; empirical probes reveal only a few coarse output directions; and the written dataset contains four varying channels, with glucose as the only physiological observation. Define two latent parameter/policy cells as **observationally equivalent** when, over a prespecified ensemble of realistic meals, insulin actions, activity and longitudinal contexts, their multi-scale output and event-response distributions cannot be separated beyond the same-cell different-calendar/noise floor. Define **effective generative dimension** as the number and geometry of independent perturbation directions that remain distinguishable after this observation map, feedback, temporal dependence and noise—not as a raw integer count of states or parameters. A valid capacity claim must therefore measure output-space sensitivity or Fisher-information rank, local/global participation ratio, packing and coverage above the same-person floor, event-response diversity, longitudinal innovation, and where real-person forecast learning saturates. White sensor noise can raise entropy and covariance rank without adding a new response function, so no single intrinsic-dimension statistic should be converted directly into rows.

Behavior is nevertheless valuable when described correctly. Meal timing and size, missed or delayed boluses, controller mode, rescue carbohydrates, and treatment settings create different causal input-response contexts that a forecaster should learn. They increase **policy and event coverage**, not physiological population size. Longitudinal processes can add useful within-person regimes, but only until their season-matched saturation curve reaches its floor. The v5 AR(1), weekends, site changes, illness/exercise stand-ins, and 28-day cycle improved day-scale hierarchy; the v6 climate created a modest January–July contrast but not continuing annual innovation. A repeating sine is a regime schedule, not a source of indefinitely new information.

Controller and sensor effects create two further traps. First, closed-loop insulin is both a cause of future glucose and a response to recent glucose; a controller can cancel a body perturbation by changing basal, making physiology less distinguishable, while future controller actions leak future glucose if supplied to a forecaster. Second, sensor noise, gaps, clipping, compression lows, quantization, and site changes matter to observation realism, but independent noise realizations do not create new bodies or independent days. Loop and OpenAPS implementations are therefore useful policy layers, not substitutes for physiology ([Tidepool simulator](https://github.com/tidepool-org/data-science-simulator); [PyLoopKit](https://github.com/tidepool-org/PyLoopKit)).

## A Bayesian Hovorka stack is the primary route; S2017 is the benchmark

No serious candidate has already crossed the requested bar. Published validations usually cover controlled meals, overnight control, one day, or several days, using tens to hundreds of virtual subjects. **No located paper demonstrates realistic joint 90–365-day CGM/insulin/carbohydrate records for a thousand-person population, much less a 132.8-million-row forecasting corpus.** “Theoretically capable” below means that the architecture can represent and sample the required hierarchy if new population and longitudinal validation succeeds; it does not mean that an already validated corpus engine exists.

| Serious alternative | Why it could scale in principle | Evidence and licensing limit | Decision |
|---|---|---|---|
| **py-mgipsim + validated posterior population and slow-state layer** | Python-native vectorized/JIT simulation; meals, physical activity, MDI/pump/hybrid closed loop and state export; an added joint posterior and correlated daily latent process could create a much larger accepted population | Only 20 supplied subjects; no validated thousand-person posterior or multi-month biological drift. Authors describe open-source copyleft distribution, but the exact repository license and redistribution obligations must be verified before adoption | **Primary economical prototype** ([Siket et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11926810/); [official repository](https://github.com/illinoistech-itm/py-mgipsim)) |
| **Hovorka/Deichmann + Cambridge Bayesian population methods** | Modular glucose/insulin core plus acute and prolonged exercise; joint Bayesian e-cloning preserves covariance; hierarchical work measured 12-week day-to-day variation, including 38–79% insulin-sensitivity and 27–48% insulin-action-timing variability | E-cloning used 12 young subjects and the longitudinal study eight adults; components are fragmented, with no located maintained, permissively licensed package unifying population, exercise, sensor and behavior | **Strongest clean-room scientific architecture; higher implementation cost** ([Haidar et al., 2013](https://pubmed.ncbi.nlm.nih.gov/23864149/); [Ruan et al., 2017](https://www.repository.cam.ac.uk/bitstreams/7cdc9336-46b0-4233-9103-1c9b6462eabe/download); [Deichmann et al., 2023](https://www.biorxiv.org/content/10.1101/2021.06.09.447693v1.full)) |
| **OHSU VPP** | Published generate–screen–validate pipeline, exercise, circadian sensitivity and CGM noise; reported accepted populations of 99 single-hormone and 90 dual-hormone subjects | Validation used 20 adults over 3.5-day scenarios; the public MATLAB repository exposes no clear software license, so article CC BY terms do not establish code-reuse rights | **Best acceptance-method precedent; port or reuse only after license clarification** ([Resalat et al., 2019](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301); [repository](https://github.com/petejacobs/T1D_VPP)) |
| **Licensed UVA/Padova S2017** | 300 joint-distribution subjects; improved hypoglycemia/counterregulation, intraday insulin-sensitivity variability, dawn phenomenon, variable basal/ICR, newer insulin and sensor models | Published validity extends from a single meal to **one day**, not months; exercise and illness are not established long-horizon modules. Access is licensed/requested, MATLAB-dependent, and automation/export/redistribution rights require written confirmation | **Best short-horizon benchmark, not an assumed corpus engine** ([Visentin et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5851236/); [provider](https://tegvirginia.com/diabetes-simulation/); [API limitations](https://doi.org/10.1109/sami58000.2023.10044485)) |
| **Constrained mechanistic/digital-twin hybrid** | A mechanistic core plus posterior or bounded residual dynamics can absorb data-derived heterogeneity, omitted context and sensor effects while preserving mass/rate constraints | ReplayBG evidence is chiefly retrospective replay; T1DSim_AI uses two-week records split into five-hour sequences. Neither proves stable 90–365-day free rollout; T1DSim_AI licensing restricts use and redistribution | **High-upside fallback for specific residual misses, never the first corpus engine** ([ReplayBG](https://doi.org/10.1109/TBME.2023.3286856); [T1DSim_AI](https://doi.org/10.1007/s00521-026-12018-x); [T1DSim_AI license](https://github.com/mosqueralopez/T1DSim_AI/blob/main/LICENSE)) |

The primary route should not be interpreted as “install py-mgipsim and generate more seeds.” It is a composed system: an extended Hovorka mechanistic core; a joint posterior over identifiable fixed clinical/physiological quantities; correlated daily latent states informed by the Cambridge 12-week estimates; explicit meal/activity/illness/site processes; a mixture of manual and automated therapy policies; a separately validated CGM/device process; and OHSU-style per-person challenge screening. Posterior draws must be clustered into observable equivalence classes, because 10,000 samples from a posterior fitted to a small cohort do not constitute 10,000 independent physiologies. This route is recommended because it buys the cheapest falsifiable experiment in the repository’s Python stack; Hovorka/Deichmann from components is the fallback if py-mgipsim’s supplied model or license blocks the required population work.

S2017 is the fairest benchmark because it supplies a larger, correlated, clinically checked virtual population and richer within-day dynamics than S2008. A written feature/license matrix, automation and export rights, parameter access, and throughput estimate are prerequisites. It can establish whether the open primary route matches a respected short-horizon simulator under identical meal, insulin, and sensor scenarios. It cannot establish multi-month realism by authority: its own published scope is one day, and FDA acceptance concerns a defined preclinical controller-testing role rather than ML-corpus generation ([Cobelli and Kovatchev, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10658679/)).

Therapy code such as Loop remains useful as a policy layer, not a physiological alternative. Likewise, richer meal absorption or a constrained residual model should be introduced only after a prespecified event-response or residual-dynamics miss shows what the added component must fix. This keeps implementation complexity tied to held-out evidence rather than nominal model size.

## Hard vetoes and staged gates prevent a plausible-looking failure

Capability has three independent claims: **fit** to untouched real distributions, **capacity** that continues to add support, and **utility** that improves forecasting on untouched real people. A pass in one cannot compensate for failure in another. There is no literature-standard acceptance suite for this exact corpus, so the operational thresholds below are explicitly labeled **proposed engineering thresholds** unless they are existing repository rules. MMD, classifier two-sample tests, TSTR, block bootstrap, and identifiability analysis are established methods; their numerical cutoffs here are project decisions ([Gretton et al., 2012](https://jmlr.csail.mit.edu/papers/v13/gretton12a.html); [Lopez-Paz and Oquab, 2017](https://arxiv.org/abs/1610.06545); [Esteban et al., 2017](https://arxiv.org/abs/1706.02633)).

| Decision layer | Operational rule | Status |
|---|---|---|
| Leakage veto | No future glucose, controller-derived insulin, unobserved planned event, or parameter fitted with data at/after forecast origin | Hard veto; consistent with the project’s past-only contract |
| Physiology veto | Every retained patient passes bounds, finite integration, nonnegative-state assertions where applicable, qualitative challenge directions, and recovery tests; ≥99.9% steps need no repair/clipping | Hard veto; **proposed engineering threshold** |
| Audit-independence veto | Disjoint real people for generator calibration, final distribution audit, and utility testing | Hard veto; experimental-design requirement |
| Realism gate | Keep the nine-metric median-in-real-p10–p90 check as smoke only; then require ≥90% prespecified normalized distances \(R_m\le1.25\), every critical \(R_m\le1.50\), overall held-out C2ST AUC ≤0.60, and critical hierarchy ratios 0.80–1.25 of real | **Proposed engineering thresholds**, calibrated by real-versus-real splits |
| Coverage gate | ≥95% synthetic precision, ≥90% real coverage overall and ≥80% in rare-event subgroups in several raw/summary/learned representations; self-neighbor distances comparable with matched real data | **Proposed engineering thresholds** |
| Longitudinal gate | \(D_{\text{sat}}\) is the first checkpoint with median prefix/tail ratio ≤1.25 and upper 95% bound ≤1.50; same-cell second calendars count separately only if distance ratio ≥1.25 with lower bound >1.0 | **Proposed engineering thresholds**, extending the repository’s 1.25 floor |
| Capacity veto | Qualified equivalence classes × measured \(D_{\text{sat}}\) × 288 must reach the claimed row count; no extrapolation from nominal draws | Hard arithmetic veto for a 132M claim |
| Utility veto | Against matched scratch controls, mean MARD gain >0.03, same sign on ≥2 of 3 person draws, person-bootstrap 95% interval excluding zero, and no critical slice worsened >0.03 | Existing 0.03 repository rule plus **proposed confirmation requirements** |

After the vetoes, use the repository notes’ **100-point scorecard**: physiological qualification 15, marginal/treatment/missingness/rare-event fit 20, multivariate temporal and hierarchical fit 20, coverage and non-repetitive capacity 25, and held-out-real forecast utility 20. **Go requires no veto, at least 85/100 overall, at least 70% in every domain, all critical distribution metrics passing, exact capacity demonstrated, and replicated utility.** A score of 70–84 means revise and repeat the pilot; below 70, any veto, or capacity below 10% of target means stop. Even a score above 85 authorizes only a 5–10-million-row rehearsal until capacity and utility dose-response remain positive ([evaluation criteria](notes/evaluation_criteria.md)).

The realism audit should cover observation and marginal processes; multivariate cross-correlations and spectra; event-conditioned meal, insulin, exercise, illness, site, and controller responses; and person/day hierarchy. People—not rows—must be the outer bootstrap unit. Distances should be normalized by independent real-versus-real splits,

\[
R_m=\frac{D_m(S,R_{\text{audit}})}
{\operatorname{median}_bD_m(R_b^{(1)},R_b^{(2)})},
\]

so a scientifically trivial miss does not become an automatic rejection merely because millions of rows make a significance test powerful. Missingness is a marked temporal process, not just a null fraction. Closed-loop cross-correlation must test both treatment-to-glucose and glucose-to-future-insulin directions. Rare glucose events should be counted as episodes and person-months rather than five-minute rows.

Capacity requires more than “no exact duplicates.” Use non-overlapping days for primary accounting, event windows for rare-response accounting, and 7/28-day blocks for longitudinal structure. Measure bidirectional real↔synthetic coverage, synthetic self-repetition, rolling and season-matched saturation, estimand-specific effective sample size, conditional innovation/entropy, and forecast-learning curves. A nominal virtual patient is credited only after its challenge-response vector and longitudinal embedding clear the same-body/different-calendar noise floor. If the arithmetic veto fails, the system may still pass as a smaller targeted augmenter, but it must not be described as a 132M-capacity generator.

## Seven low-cost gates can stop the project before bulk generation

The existing `PLAN.md` makes several sound choices that should remain: **past-only features; person-held-out evaluation; a 0.03 MARD materiality bar; matched architecture, context, loss, and seed; scratch ConvTransformer rather than already-pretrained CITRAS for the decisive pretraining test; separate tests for pretraining, mixed batches, rare-event augmentation, and model-as-forecast-baseline; realism before training; and explicit below-70 and post-meal slices** ([current plan](../../synthetic/PLAN.md)). Its Phase 3 model-as-baseline work remains worthwhile and independent of corpus scale: a fitted compartment state or person parameter can help real-data forecasting even if simulation never becomes a large training source.

What should change is the assumption that passing the nine-metric gate justifies cohort generation. The gate becomes a smoke test; one-way nearest-real embedding distance becomes bidirectional precision/coverage; real people are split into calibration, audit, and utility partitions; the second-calendar test and equivalence-class packing happen before scaling; utility controls include update-matched repeated real data and mechanism-destroying ablations; and current S2008 output is capped at measured support. v6 seasonal amplitudes should not be increased to force novelty because the four-person probe already lost TIR realism while failing within-season capacity.

| Stage | Smallest useful experiment and gate | Stop condition |
|---|---|---|
| **0. Freeze evidence and qualify models** | Freeze people/splits, events, feature cutoffs, challenge scenarios, and metrics. For S2008 and the py-mgipsim candidate, run sensitivity/Fisher-rank and profile checks on the parameters proposed for population variation. Obtain S2017 licensing/export facts and clarify OHSU/py-mgipsim licenses. | Stop an axis if it is observationally null or physiologically implausible; stop an implementation if rights or reproducibility fail. |
| **1. Close the current-generator question** | Run v5 on 16–30 representative people × 36 days (<0.4M nominal rows), including solver, duplicate, hierarchy, event-sign, lag/spectrum, and C2ST smoke checks. Then run the missing second-calendar test on matched cells. | If broad realism fails, C2ST AUC >0.75, hierarchy ratios leave 0.70–1.30, or calendars do not separate, retain only the already supported capped pilot and stop S2008 scaling. |
| **2. Fast utility screen for the capped S2008 corpus** | Generate no more than the measured 120–180 cells × 30 days. Run scratch ConvTransformer on the three existing 27-person draws: real-only, synthetic-only TSTR, synthetic→real, real+synthetic, repeated-real update control, event-shuffled synthetic, and person-shuffled synthetic. | Stop S2008 augmentation if no legitimate arm gains >0.03 MARD, TSTR loses to persistence, shuffled controls keep the gain, or critical slices worsen >0.03. Do not generate more S2008 rows. |
| **3. Primary-route prototype** | In py-mgipsim, fit or approximate a joint posterior over a small identifiable parameter set; add correlated daily latent insulin sensitivity/action timing; use existing activity/meal/therapy layers; screen 500 candidate subjects with OHSU-style challenge acceptance. Compare identical short scenarios with S2017 if accessible. | Stop if accepted yield <80% without broad clipping, outputs cluster around the 20 supplied profiles, posterior correlations hit boundaries, or S2017/real event responses are systematically missed. The 80% figure is a proposed engineering screen, not a literature standard. |
| **4. Untouched distribution audit** | Simulate 80–200 accepted people × 60 days (about 1.4–3.5M rows) and run full marginal, joint temporal, event, missingness, hierarchy, MMD/energy, C2ST, and bidirectional coverage tests against audit-only real people. | Stop unless realism and coverage thresholds in the decision table pass. Add Dalla Man meal dynamics only if prespecified meal-response failures dominate; add a hybrid residual only if specific unexplained dynamics remain. |
| **5. Longitudinal capacity** | Simulate 12–24 representative accepted people × 365 days (about 1.3–2.5M rows), with paired calendars. Measure rolling and season-matched saturation, ESS, conditional innovation, treatment-setting transitions, and equivalence-class stability. | Credit only measured \(D_{\text{sat}}\). Stop the 132M route unless required-user arithmetic can be met by qualified output classes, not parameter draws. |
| **6. Causal utility and dose response** | Using whole qualified people capped at \(D_{\text{sat}}\), test nested 0.125×, 0.25×, 0.5×, 1×, 2×, and 4× doses with the Stage-2 controls; promote from 27-person to three 100-person real draws only after a pass. | Stop when two consecutive doublings gain <0.03 MARD, intervals include no improvement, ablations retain the gain, or gains fail to replicate across people. |
| **7. Rehearse, then scale incrementally** | Only after all vetoes clear, generate auditable 5–10M-row shards with manifests and per-shard fidelity, duplicate, event, coverage, and utility checks. A full corpus proceeds shard by shard only if arithmetic and dose response still support it. | Stop on metric drift, rising repetition, saturated coverage, or utility plateau—even if fewer than 132,772,529 rows have been written. |

This ordering minimizes sunk cost. The current generator receives one capped, decisive scratch-model utility test because it already exists and may still help scarce-data or rare-event slices. The new primary route earns expensive posterior fitting and year-long simulation only after short challenge scenarios and a 60-day untouched audit pass. The licensed benchmark is queried before purchase and used for matched short scenarios, not assumed to solve the corpus problem. At no point is a 132M file generated merely to discover afterward that 98–99% of it resamples covered support.

## Conclusion

The decisive bottleneck is not simulation throughput but **the number of independently qualified observable response functions multiplied by the duration over which each continues to innovate**. The current S2008 generator has improved from a roughly 14-day stationary day-cloud to a provisional 30-day one, but its 30 fixed bodies, weak jitter observability, coarse behavior-dominated separability, sensor/controller confounding, and failed annual-capacity probe prevent a credible 132M claim. Its scientifically honest output is a low-million-row pilot whose value must be established on untouched real people.

The viable path is therefore conditional and modular: build a correlated posterior population around an open Hovorka implementation, introduce empirically grounded slow states, screen every patient and run, and let real-data coverage and forecasting dose-response determine corpus size. If that route saturates at 5–10 million rows yet improves rare-event or scarce-data forecasting, that smaller corpus is the successful result. If it cannot clear the hard gates, no parameter count, annual sine, controller variety, or sensor noise should be used to manufacture the appearance of capacity.

## References

Primary literature and official repositories, in priority order:

- Visentin et al. (2018), UVA/Padova S2017 and its single-day validation scope: [primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5851236/).
- Kovatchev et al. (2009), S2008 virtual population and preclinical simulator: [primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC2681269/).
- Visentin et al. (2014), S2008/S2013 clinical-trace comparison: [primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4074748/).
- Haidar et al. (2013), Cambridge stochastic Bayesian e-cloning: [PubMed record](https://pubmed.ncbi.nlm.nih.gov/23864149/).
- Ruan et al. (2017), 12-week hierarchical day-to-day variability: [author manuscript](https://www.repository.cam.ac.uk/bitstreams/7cdc9336-46b0-4233-9103-1c9b6462eabe/download).
- Resalat et al. (2019), OHSU statistical virtual-patient population: [primary paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301).
- Siket et al. (2025), py-mgipsim: [primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11926810/) and [official repository](https://github.com/illinoistech-itm/py-mgipsim).
- Dalla Man et al. (2007), modular meal glucose–insulin model: [primary paper](https://doi.org/10.1109/TBME.2007.893506).
- Cappon et al. (2023), ReplayBG personalized digital twins: [primary paper](https://doi.org/10.1109/TBME.2023.3286856).
- Roquemen-Echeverri et al. (2026), T1DSim_AI physiology-constrained neural twins: [paper](https://doi.org/10.1007/s00521-026-12018-x).
- `simglucose`: [official repository](https://github.com/jxx123/simglucose) and [0.2.11 package record](https://pypi.org/project/simglucose/0.2.11/).
- Repository measurements: [current capacity audit](notes/current_model.md), [evaluation criteria](notes/evaluation_criteria.md), [alternative-model audit](notes/alternative_models.md), [variability report](../../synthetic/VARIABILITY.md), [long-stay report](../../synthetic/LONG_STAY.md), [v5 probe](../../synthetic/LONG_STAY_PROBE.json), [v6 probe](../../synthetic/LONG_STAY_SEASON.json), and [existing plan](../../synthetic/PLAN.md).
