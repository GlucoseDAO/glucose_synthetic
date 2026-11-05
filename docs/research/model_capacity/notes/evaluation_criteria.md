# Synthetic glucose model capacity

## What decision is being made?

### Takeaway

A simulator should be approved for a 132,772,529-row corpus only if it independently passes three tests: distributional fidelity, non-repetitive corpus capacity, and causal forecasting utility. Passing one does not imply either of the others.

### Cited Findings

- Synthetic time-series work explicitly separates diversity, fidelity, and usefulness; TimeGAN measures usefulness by training a predictor on synthetic sequences and testing it on real sequences. [Yoon, Jarrett, and van der Schaar, 2019](https://www.vanderschaar-lab.com/papers/NIPS2019_TGAN_Main.pdf)
- The earlier medical time-series GAN paper introduced Train on Synthetic, Test on Real (TSTR) and observed that the reverse test, Train on Real, Test on Synthetic, can miss mode collapse. [Esteban, Hyland, and Rätsch, 2017](https://ar5iv.labs.arxiv.org/html/1706.02633)
- The current repository gate tests nine per-person medians against broad real 10th–90th percentile bands. It does not test the joint distribution, hierarchy, corpus capacity, or forecast utility. [Repository realism implementation](../../../../src/synthetic/realism.py)
- The target file contains 132,772,529 five-minute rows, equivalent to 461,015.73 person-days. The repository found that 180 current behavior-grid users support about 1,555,200 rows at a measured 30-day saturation horizon, only about 1.17% of the target. [Repository long-stay evidence](../../../synthetic/LONG_STAY.md)
- The repository's earlier synthetic pretraining experiment tied its control at 10.293 versus 10.295 validation MARD, but used a model that already had a large real-data pretraining history; the repository correctly treats this as inconclusive for scratch-model utility. [Repository synthetic plan](../../../synthetic/PLAN.md)

### Inferences

- Use three separate claims:
  1. **Fit:** samples resemble held-out real people under prespecified statistics.
  2. **Capacity:** adding synthetic people or days continues to expand covered support rather than resampling an already-filled cloud.
  3. **Utility:** adding synthetic data causes a reproducible improvement on untouched real people.
- Do not average these claims into one number until all hard gates pass. A physiologically plausible simulator may have low observable dimension; a distribution-matched simulator may memorize or repeat; a diverse simulator may teach the wrong forecasting map.
- Treat 132,772,529 as a requested storage size, not evidence of 132,772,529 useful observations. The relevant units are distinct people, useful person-days, event episodes, and effective forecast windows.

### Gaps

- No published method supplies universal acceptance cutoffs for this exact CGM/insulin/carbohydrate use case. The numerical thresholds below are proposed project decisions calibrated to real-versus-real variability and the repository's existing 0.03-MARD noise floor, not literature constants.
- The repository has not yet established an independent audit split of real people that was never used to tune the generator.

## How should realism be assessed beyond marginal distributions?

### Takeaway

Realism should be evaluated on held-out people at four linked levels: observation process, multivariate temporal dynamics, event-conditioned response, and person/day hierarchy. Every distance should be calibrated against the distance between independent real cohorts, because with millions of rows a significance test will detect scientifically negligible differences.

### Cited Findings

- Maximum Mean Discrepancy (MMD) is a consistent kernel two-sample framework when a characteristic kernel is used; exact computation is quadratic, with linear-time alternatives available. [Gretton et al., 2012](https://jmlr.csail.mit.edu/papers/v13/gretton12a.html)
- A classifier two-sample test labels real and synthetic observations, trains on one split, and evaluates on a held-out split; under equal distributions, held-out accuracy should be near chance. [Lopez-Paz and Oquab, 2017](https://arxiv.org/html/1610.06545v4)
- TimeGAN's discriminative score uses a post-hoc sequence classifier, while its predictive score trains a next-step predictor on synthetic sequences and evaluates it on real sequences. These target temporal structure rather than only marginals. [Yoon, Jarrett, and van der Schaar, 2019](https://www.vanderschaar-lab.com/papers/NIPS2019_TGAN_Main.pdf)
- A longitudinal synthetic-EHR evaluation combined marginals, MMD, discriminative score, trajectories, pairwise correlations, autocorrelation, TSTR, and real-plus-synthetic utility, illustrating why no single fidelity statistic is sufficient. [Zhang et al., 2023](https://www.nature.com/articles/s41746-023-00834-7)
- The stationary bootstrap was developed to estimate uncertainty for statistics of weakly dependent stationary observations by resampling random-length blocks. [Politis and Romano, 1994](https://doi.org/10.1080/01621459.1994.10476870)
- The repository's real data show hierarchy that the early simulator missed: real successive daily means had median lag-1 correlation 0.280, synthetic had -0.180; real within-person daily-mean SD was 20.91 mg/dL versus 8.02 synthetic; and real 14-day block means wandered by 0.413 of day-to-day SD. [Repository variability evidence](../../../synthetic/VARIABILITY_VS_TRAIN.json)
- The current nine-metric gate covers mean glucose, coefficient of variation, TIR 70–180, TBR 70, TAR 250, mean absolute step, carbohydrates/day, total daily insulin, and meal rise. Its pass condition is only that each synthetic median lies inside the corresponding real p10–p90 band. [Repository realism implementation](../../../../src/synthetic/realism.py)

### Inferences

Use people, not rows, as the outer resampling unit. Create three disjoint real partitions:

1. **Generator calibration people:** may be used to set parameter priors and behavior ranges.
2. **Distribution audit people:** used once for the realism and capacity gate.
3. **Forecast utility people:** never used to tune the generator or forecasting model.

Within the audit partition, repeat 100 stratified person-level splits. For every statistic \(m\), estimate a real-real reference distance and report

\[
R_m=\frac{D_m(S,R_{\text{audit}})}
{\operatorname{median}_b D_m(R_b^{(1)},R_b^{(2)})}.
\]

Use person-stratified stationary or moving-block bootstrap intervals for statistics that depend on adjacent days. Do not bootstrap individual five-minute rows.

Evaluate the following prespecified views.

1. **Observation and marginal process**
   - Per-person and per-day distributions for CGM, basal, bolus, carbohydrates, total daily dose, event counts, zero mass, and upper-tail dose/event sizes.
   - CGM quantiles at 0.1%, 1%, 10%, 50%, 90%, 99%, and 99.9%; durations and transition rates for below 54, below 70, 70–180, above 180, and above 250 mg/dL.
   - First-difference and second-difference distributions, sensor noise after subtracting a smooth latent curve, clipping, quantization, and impossible jumps.
   - Missingness as its own marked point process: fraction missing, gap-start hazard by hour, gap-length survival curve, gaps conditional on glucose band, recent rate of change, meals, boluses, and person. A simulator with no missingness does not match a real corpus with informative gaps.

2. **Multivariate temporal dynamics**
   - ACF and partial ACF of CGM and treatment channels at 5, 10, 15, 30, 60, 120 minutes and 1, 2, 7, and 28 days.
   - Cross-correlation functions over at least ±6 hours for carbohydrate→CGM, bolus→CGM, basal→CGM, carbohydrate→bolus, and CGM→future closed-loop insulin. The last direction is essential because a controller makes insulin an effect of glucose as well as a cause.
   - Log power spectral density and coherence in prespecified bands: 10–30 minutes, 30–120 minutes, 2–8 hours, circadian, weekly, and 20–35 days. Compare band power and spectral shape, not just a periodogram plot.
   - Multi-resolution sequence tests on 2-hour, 24-hour, 7-day, and 28-day windows. Use both MMD/energy distance and a held-out classifier two-sample test so that a miss by one representation is visible.

3. **Event-conditioned response**
   - For isolated meals, stratify by carbohydrate size, time of day, baseline CGM, insulin-on-board proxy, meal bolus timing, and delivery mode. Compare the entire 0–4-hour response curve plus rise at 30/60/120 minutes, peak rise, time to peak, area above baseline, and recovery time.
   - Apply the same design to bolus-without-meal, missed bolus, correction bolus, basal suspension, exercise, illness, and infusion-site changes when those labels or defensible proxies exist.
   - Compare response distributions, not average impulse responses. Tail outcomes after events are directly relevant to hypoglycemia and severe hyperglycemia.
   - Include negative controls: pseudo-events at matched clock times and shuffled event times. A purported meal response should exceed its pseudo-event response.

4. **Per-person and longitudinal hierarchy**
   - Decompose every daily feature into between-person variance, within-person variance, lagged day effects, and residual variance. Compare intraclass correlations and the joint covariance of random effects.
   - Compare distributions of per-person means, per-person SDs, slopes over 14/30/90 days, weekday effects, and block-to-block drift.
   - Test whether person identity is recoverable at a similar rate from real and synthetic windows. Near-perfect recovery from synthetic but not real implies overly fixed virtual people; chance recovery implies insufficient stable person structure.
   - Rare events must be assessed as episodes: incidence per person-month, duration, severity, recurrence interval, preceding treatment context, and recovery. Row prevalence alone overweights long episodes.

Proposed project gates:

- **Existing nine metrics:** retain the current median-inside-real-p10–p90 gate as a cheap smoke test, but add a tail condition: synthetic p10, median, and p90 must each be within 0.5 real IQR of the corresponding real quantile. No critical glucose-safety metric may move in the wrong direction to compensate for another.
- **Reference-normalized distances:** at least 90% of prespecified statistics must have \(R_m\le1.25\); every critical statistic must have \(R_m\le1.50\); and the person-block-bootstrap upper 95% bound must be below 1.50 for mean glucose, TBR, TAR, event-response curves, and missingness.
- **Classifier two-sample test:** balanced held-out AUC must be at most 0.60 overall and at most 0.65 in each major subgroup, with upper 95% confidence bounds at most 0.65 and 0.70 respectively. Chance is 0.50; these are practical effect-size thresholds, not a claim of equality.
- **Temporal curves:** normalized integrated absolute error of each ACF, cross-correlation, and log-spectrum must be at most the 90th percentile of the same error across real-real splits. No single clinically critical lag or spectral band may exceed twice the real-real median error.
- **Event responses:** for events with at least 100 real episodes and 100 synthetic episodes, incidence-rate ratios must be 0.80–1.25, median response summaries must be within 0.25 real IQR, and p10/p90 response summaries within 0.5 IQR. For rarer events, require compatible bootstrap intervals and report that power is limited rather than declaring a pass.
- **Hierarchy:** between-person SD, median within-person SD, and lag-1/7/28 day dependence for every critical daily feature must be 0.80–1.25 of real. This is stricter and more informative than checking only pooled distributions.

### Gaps

- Exercise, illness, infusion-site changes, and some closed-loop correction events may not have reliable labels in the real corpus. Proxy definitions must be frozen before looking at synthetic results.
- A JEPA embedding can provide a useful learned view, but the repository's encoder was not validated as sufficient for all clinically relevant event tails. Raw and hand-engineered views remain necessary.
- Nonstationary calendar effects make one global block-bootstrap model questionable; uncertainty should also be checked within seasons and delivery modes.

## How should non-repetition and useful corpus capacity be measured?

### Takeaway

Capacity is the number of distinguishable people, days, event episodes, and forecast windows before coverage and downstream learning saturate. It cannot be inferred from the nominal row count. Use exact duplicate checks, bidirectional embedding coverage, saturation curves, effective sample size, conditional entropy, and forecast-learning curves together.

### Cited Findings

- For a weakly stationary scalar series, effective sample size for estimating a mean is \(N_{\mathrm{eff}}=N/(1+2\sum_{t\ge1}\rho_t)\); estimation requires truncating noisy high-lag autocorrelations. [Stan reference on ESS](https://mc-stan.org/docs/2_19/reference-manual/effective-sample-size-section.html)
- ESS is estimand-specific: the same dependent record can have different effective sizes for means, tails, event rates, and model gradients. The classical ESS definition is tied to matching the variance of a particular estimator, not to generic “dataset uniqueness.” [Bayley and Hammersley, 1946](https://doi.org/10.2307/2983560)
- Precision/recall-style generative metrics attempt to separate fidelity from diversity, but common k-nearest-neighbor estimators can be misleading in high ambient dimension and sensitive to outliers. [Khayatkhoei and AbdAlmageed, 2023](https://proceedings.mlr.press/v202/khayatkhoei23a/khayatkhoei23a.pdf); [Park and Kim, 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Park_Probabilistic_Precision_and_Recall_Towards_Reliable_Evaluation_of_Generative_Models_ICCV_2023_paper.pdf)
- The repository already uses an energy-distance saturation curve: distance from the first \(n\) days to a held-out tail is divided by a same-person random-split floor. The current long-stay model reached the floor by the 30-day checkpoint; its 30/45/60/90-day ratios were 1.12/1.05/0.97/0.87 against a 1.25 floor. [Repository long-stay evidence](../../../synthetic/LONG_STAY.md)
- The repository found no literal duplicate days, yet the day distribution was already full after roughly two weeks in v4. This demonstrates that “no exact copies” is much weaker than “new useful support.” [Repository variability study](../../../synthetic/VARIABILITY.md)
- The existing embedding tool reports only synthetic-to-nearest-real cosine distance and a pooled PCA plot. It does not measure real-to-synthetic coverage, synthetic-to-synthetic repetition, matched-size baselines, or subgroup coverage. [Repository embedding implementation](../../../../src/jepa_embed/compare.py)

### Inferences

Use non-overlapping 24-hour windows for the primary capacity accounting, with separate 2-hour event windows and 7/28-day longitudinal windows. Overlapping windows may be used for model training but must not be counted as independent capacity.

Run these tests:

1. **Literal and deterministic duplicate audit**
   - Hash exact raw windows and versions rounded to clinically irrelevant tolerances, for example CGM to 1 mg/dL, insulin to device resolution, and carbohydrates to logged resolution.
   - Check duplicates within a person, across synthetic people, across generator seeds, and against all real calibration/audit windows.
   - Require zero exact cross-person trajectory duplicates. Require rounded duplicate rate below the real-real rounded duplicate rate plus its 95% upper confidence limit.
   - Re-run identical latent parameters under different behavior seeds. If generated state or sensor traces repeat outside event intervals, record the deterministic repeated fraction.

2. **Bidirectional coverage in multiple representations**
   - Use standardized daily summaries, raw multi-channel windows, a forecasting encoder, and the repository JEPA embedding.
   - Match real and synthetic sample counts and subgroup composition before nearest-neighbor comparison.
   - **Synthetic precision:** at least 95% of synthetic windows must lie within the real-real 95th-percentile nearest-neighbor radius.
   - **Real coverage:** at least 90% of held-out real windows overall and 80% in each rare-event subgroup must lie within the same calibrated synthetic radius.
   - **Self-repetition:** the synthetic-to-synthetic nearest-neighbor median must be 0.80–1.25 of the matched real-to-real median; no more than 1% of synthetic windows may fall below half the real-real first-percentile distance.
   - Repeat over several embedding dimensions and neighborhood sizes because high-dimensional kNN metrics are not intrinsically reliable.

3. **Within-person and between-calendar saturation**
   - Keep the repository's prefix-to-held-out-tail energy-distance curve at 14, 30, 45, 60, 90, 120, 180, and 365 days.
   - Add rolling-origin curves and season-matched tails; a January prefix compared with July is not evidence that a second January is novel.
   - Define \(D_{\text{sat}}\) as the first tested duration at which the median ratio is at or below 1.25 and its upper 95% bound is at or below 1.50. Capacity receives credit only through that checkpoint.
   - For a second calendar seed with the same physiology/behavior cell, require its distance from the first seed to exceed the within-stay half-versus-half distance by a factor of 1.25, with lower 95% bound above 1.0. Otherwise it is additional days from the same effective user, not a new user.

4. **Estimand-specific ESS**
   - Compute daily-series ESS separately for mean glucose, TBR, TAR, carbohydrates, insulin, event counts, and learned embedding principal components using a stable initial-positive/monotone autocorrelation truncation.
   - Report median and 10th-percentile ESS per 30/90/180-day stay. Do not collapse these into one “ESS rows” number.
   - For rare events, use the effective number of independent episodes or person-months. Five-minute rows inside one hypoglycemic episode are one episode, not dozens of independent tail samples.
   - Report the number of distinct virtual-person equivalence classes separately from within-person ESS. The product is only a rough planning bound and must be checked against coverage and learning saturation.

5. **Conditional innovation and entropy**
   - Fit the same cross-validated probabilistic sequence model to real and synthetic data using past CGM, insulin, carbohydrates, clock, and person history.
   - Compare held-out conditional negative log likelihood, innovation covariance, and entropy of next-day embedding clusters conditional on the preceding week and known past events.
   - Require synthetic conditional entropy and innovation generalized variance to be 0.80–1.20 of real overall and at least 0.70 in each key event subgroup.
   - High entropy alone is not a pass: added white noise can raise entropy while leaving event responses, low-frequency drift, and utility unchanged.

6. **Forecast-learning saturation**
   - Train the same scratch forecaster on nested synthetic sizes, selected by whole people: 0.125×, 0.25×, 0.5×, 1×, 2×, and 4× the proposed pilot corpus.
   - Evaluate every checkpoint on the same untouched real people.
   - Plot MARD against distinct synthetic people, useful person-days, and independent event episodes, not raw windows alone.
   - A capacity claim ends at the first two consecutive doublings whose mean real-person MARD gain is below 0.03 or whose person-bootstrap interval includes no improvement. Rows beyond that point may still reduce Monte Carlo error in descriptive statistics but are not demonstrated forecast-learning capacity.

For the 132,772,529-row goal, impose the arithmetic gate

\[
N_{\text{distinct users}}\times D_{\text{sat}}\times288
\ge132{,}772{,}529.
\]

Using exact ceilings, this requires 32,930 users at 14 useful days, 15,368 at 30 days, 5,123 at 90 days, 2,562 at 180 days, or 1,264 at 365 days. The repository table slightly undercounts some of these cases because it rounds down; generation planning must use ceilings.

### Gaps

- ESS for neural-network gradients is not directly observable from scalar ACFs. Forecast-learning curves are the operational check.
- Conditional entropy estimates are model-dependent; use at least one simple autoregressive density model and one sequence model, and treat disagreement as uncertainty.
- The second-calendar distinctness test proposed in the repository has not been run, so extra seeds of the same body cannot currently be counted as distinct users.

## How should physiological plausibility and identifiability constrain virtual patients?

### Takeaway

Every retained virtual patient should be individually plausible under baseline and stress scenarios, and sampled parameter directions should count as diversity only when they create identifiable, realistic differences in observable trajectories or intervention responses. Cohort-level distribution matching must not hide implausible individuals.

### Cited Findings

- Allen, Rieger, and Musante define a plausible patient as a parameter set for which parameters, model species, and experimentally measurable combinations all remain in biologically plausible ranges; a virtual population is then selected to match an empirical population. [Allen, Rieger, and Musante, 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4809626/)
- The same paper notes that QSP models are rarely identifiable from available data and warns that weighting can overrepresent spurious virtual patients. [Allen, Rieger, and Musante, 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4809626/)
- Structural identifiability asks whether perfect noise-free observations could uniquely determine parameters; practical identifiability asks whether the actual amount and quality of data constrain them. Profile likelihood distinguishes flat structural directions from finite-minimum but unbounded practical directions. [Raue et al., 2009](https://academic.oup.com/bioinformatics/article/25/15/1923/213246)
- A recent comparison recommends treating identifiability on a continuous scale and found the Fisher information matrix method gave the most consistent answers across its pharmacometric examples. [van Noort et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11247124/)
- The 2008 UVA/Padova simulator was accepted by the FDA for approximation of glucose/insulin utilization, sensor performance, subcutaneous insulin delivery, and preclinical controller testing; its developers explicitly state that good in-silico controller performance does not guarantee in-vivo performance. [Cobelli and Kovatchev, 2023](https://journals.sagepub.com/doi/10.1177/19322968231195081)
- The simulator was revised after clinical trials showed substantially more hypoglycemia than S2008 predicted. S2013 validation used 96 postmeal profiles from 24 people and compared them with 100 virtual adults. [Visentin et al., 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4074748/)
- The repository uses the open S2008 simglucose body with 30 published patients and adds its own meals, missed boluses, and controller behavior. It does not inherit the later commercial population or validation scope. [Repository synthetic plan](../../../synthetic/PLAN.md)
- In the repository's own perturbation study, v4 physiological jitter at sigma 0.10 had a distinctness ratio of 0.40 relative to a new meal-seed null; even sigma 0.25 only tied that null at 0.97. Several 40–50% parameter changes barely moved observable glucose. [Repository variability study](../../../synthetic/VARIABILITY.md)

### Inferences

Build virtual patients in this order:

1. **Define empirical priors and constraints**
   - Put bounds and correlations on identifiable clinical quantities first: body mass, total daily insulin, carbohydrate ratio, correction factor, basal need, insulin sensitivity, gastric timing, and delivery mode.
   - Map these into mechanistic parameters with a joint distribution, not independent uniform jitter.
   - Preserve clinically known correlations and age/delivery strata. Matching each parameter marginal while breaking covariance can create implausible combinations.

2. **Test structural and practical identifiability**
   - Run structural identifiability or observability analysis on the subset intended for person variation.
   - Compute the output-sensitivity Jacobian and Fisher information spectrum under realistic meal/insulin excitation and CGM noise.
   - Use profile likelihood on representative real records for the small subset proposed for estimation.
   - Collapse non-identifiable parameter combinations into identifiable composite axes, or sample them as uncertainty without claiming each draw is a new person.

3. **Qualify every retained patient**
   - Simulate fasting, ordinary mixed days, large meal, delayed meal bolus, correction bolus, missed bolus, basal suspension, exercise proxy, illness proxy, and sensor-gap scenarios.
   - Require finite integration, nonnegative physiological states where required, bounded glucose and insulin fluxes, correct response direction, and recovery rather than numerical or physiological divergence.
   - Reject an individual that leaves plausible ranges; do not rely on cohort weighting to dilute it.

4. **Validate observable equivalence classes**
   - For each sampled parameter axis, compare same-behavior output features and event-response curves with a same-body/different-calendar null.
   - Count an axis as adding virtual patients only if its median separation ratio is at least 1.25 and its lower 95% confidence bound exceeds 1.0.
   - If two parameter vectors are observationally equivalent under all realistic excitations, they occupy one effective patient cell for corpus-capacity accounting.

5. **Validate predictions, not only fitted parameters**
   - For non-identifiable models, require posterior or profile ensembles to produce narrow enough distributions for the event-response quantities used by the generator.
   - If equally fitting parameterizations predict materially different meal, insulin, or stress responses, the virtual-patient distribution is not qualified.

Proposed hard gates:

- 100% of retained virtual patients pass parameter bounds and all deterministic physiology assertions; failed draws are rejected and their rejection rate is reported.
- At least 99.9% of simulated five-minute steps complete without solver repair, clipping, NaN, or emergency fallback; any fallback must be separately analyzed rather than silently treated as data.
- All challenge scenarios have the correct qualitative response direction for every retained patient.
- At least 95% of patient-specific quantitative challenge summaries lie in real or literature-derived prediction intervals, and the cohort passes the event-conditioned distribution gates above.
- No sampled parameter axis is credited toward distinct-user capacity unless it passes sensitivity/equivalence testing.

### Gaps

- Literature-derived joint priors for all S2008 parameters may not be available. The absence of a prior is not permission for broad independent jitter; it is an uncertainty to report.
- Real observational CGM/insulin/carbohydrate data may not practically identify several mechanistic parameters without controlled perturbations.
- FDA acceptance of a simulator for controller preclinical testing does not validate long-term free-living behavior, missingness, exercise, illness, or a 132-million-row forecasting corpus.

## Why are variable, ODE-state, and parameter counts weak hints?

### Takeaway

Nominal counts describe implementation size, not the number of independently variable, observable, and learnable trajectory modes. Effective generative dimension should be measured in output space, at several temporal scales, after accounting for sensitivity, dependence, feedback, and noise.

### Cited Findings

- The participation-ratio dimension of a covariance matrix is \(D_{\mathrm{PR}}=(\sum_i\lambda_i)^2/\sum_i\lambda_i^2\); it measures how many eigenmodes substantially carry variance. A scale-dependent extension interpolates between local and global notions of dimension. [Recanatesi et al., 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9403367/)
- Structural non-identifiability occurs when different parameter combinations have the same observable effect, while practical non-identifiability occurs when available noisy data cannot constrain a theoretically identifiable parameter. [Raue et al., 2009](https://academic.oup.com/bioinformatics/article/25/15/1923/213246)
- Complex physiological detail tends to increase non-identifiability; virtual-trial guidance recommends sensitivity and identifiability analysis to balance model detail with constrained predictions. [Craig et al., 2023](https://www.frontiersin.org/journals/systems-biology/articles/10.3389/fsysb.2023.1174647/full)
- The repository gives a direct example: several nominal physiological parameters changed by 40–50% while same-meal glucose RMSE changed only 2–7 mg/dL, whereas a new meal seed changed it by about 37 mg/dL. [Repository variability study](../../../synthetic/VARIABILITY.md)

### Inferences

Raw counts fail for several reasons:

- Multiple ODE states may be algebraically constrained, rapidly slaved to the same slow mode, unobserved, or nearly invisible through the CGM measurement function.
- A deterministic state adds memory but not necessarily independent population variability.
- Nominal parameters can be correlated, fixed by steady-state initialization, canceled by controller feedback, or structurally/practically non-identifiable.
- Logged variables can be deterministic transforms of each other. Basal, bolus, and CGM are also coupled by closed-loop policy.
- Five-minute rows are heavily dependent; observation frequency increases ambient dimension without proportionally increasing independent trajectory modes.
- White sensor noise can increase covariance rank and entropy without adding physiological or forecasting-relevant dimension.

Measure effective generative dimension using a battery:

1. **Sensitivity/Fisher rank:** singular values of the whitened Jacobian from parameter and behavior perturbations to multi-scale observable summaries. Count directions above the real-noise floor, and report stable rank or participation ratio rather than an arbitrary numerical matrix rank.
2. **Global and local output participation ratio:** compute on standardized 2-hour event embeddings, daily vectors, 7-day blocks, and 28-day blocks. Compare the full scale-dependent curve with held-out real data. Proposed pass: synthetic/real ratio 0.80–1.20 at every prespecified scale, with bootstrap intervals overlapping 1.
3. **Packing and covering numbers:** count how many synthetic person-days or person-trajectories can be packed at a distance greater than the same-person/calendar noise floor, and how many held-out real neighborhoods are covered.
4. **Innovation/entropy dimension:** estimate the rank and log determinant of residual innovation covariance after conditioning on past measurements and events.
5. **Dynamical-mode dimension:** fit the same state-space or autoregressive model to real and synthetic cohorts; compare the number and time constants of modes needed to explain 90% and 99% of predictable variance.
6. **Intervention-response dimension:** perform PCA/local-dimension analysis on vectors of meal, insulin, missed-bolus, illness, and exercise responses. This prevents ordinary-day noise from hiding collapsed response diversity.
7. **Learning dimension:** measure where forecast performance stops improving as distinct synthetic people, days, and event episodes increase.

No single dimension estimate should be converted directly into rows. Use the minimum capacity implied by packing/coverage, saturation, event counts, and forecast learning.

### Gaps

- Participation ratio is a second-order measure and can miss multimodal or curved manifolds; this is why local dimension and coverage tests are also required.
- Thresholding sensitivity singular values requires a noise model and clinically meaningful output scale.
- There is no invariant scalar “true generative dimension” for a nonlinear nonstationary process; the answer depends on temporal scale and the forecast task.

## What explicit stop/go scorecard should be used?

### Takeaway

Use veto gates first, then a 100-point scorecard. A total score cannot compensate for leakage, implausible patients, inadequate support for the requested row count, or absent real-person utility.

### Cited Findings

- The repository already treats a MARD difference under 0.03 as noise and requires matched architecture, loss, context, horizon, and seed. [Repository synthetic plan](../../../synthetic/PLAN.md)
- Repository competition work found pooled evaluation optimistic because about half of test people also appeared in training; new-person performance was the relevant number. [Repository competition lessons](../../../COMPETITION_LESSONS.md)
- The repository also found that future basal and bolus leak the target in closed-loop data, because future controller actions are functions of future glucose. [Repository competition lessons](../../../COMPETITION_LESSONS.md)
- The current long-stay experiment uses a 1.25 same-sample floor for energy-distance saturation and reports hierarchy quantities in addition to the nine-metric gate. [Repository long-stay experiment](../../../../src/synthetic/uva_padova/long_stay_probe.py)

### Inferences

Hard vetoes:

1. **Leakage veto:** any future glucose, future controller-derived basal/bolus, announced future event outside the deployment contract, or parameter fitted using data at/after forecast origin.
2. **Physiology veto:** any retained virtual patient fails hard bounds or challenge-response direction.
3. **Audit-independence veto:** generator knobs were tuned on final audit or utility people.
4. **Capacity veto for the 132M claim:** qualified distinct-user count times measured useful days times 288 is below 132,772,529.
5. **Utility veto:** no qualifying scratch-model arm improves held-out-real new-person MARD by more than 0.03 with the required replication.

Score only after vetoes:

- **Physiological qualification — 15 points**
  - 5: individual plausibility and numerical robustness.
  - 5: identifiability/sensitivity and defensible parameter priors.
  - 5: intervention and stress-response validity.
- **Marginal, treatment, missingness, and rare-event fit — 20 points**
  - 8: critical quantiles and current nine metrics.
  - 6: insulin/carbohydrate/event and missingness process.
  - 6: rare-event incidence, duration, severity, and context.
- **Multivariate temporal and hierarchical fit — 20 points**
  - 6: MMD/energy and classifier two-sample gates.
  - 6: ACF, spectra, cross-correlations, and coherence.
  - 8: event responses and between/within-person hierarchy.
- **Coverage and non-repetitive capacity — 25 points**
  - 5: literal/rounded duplicate and deterministic-repeat audit.
  - 7: bidirectional multi-representation precision/coverage.
  - 8: saturation, ESS, entropy, and calendar distinctness.
  - 5: capacity arithmetic reaches the requested scale.
- **Forecast utility — 20 points**
  - 4: synthetic-only TSTR beats persistence and approaches a real-only model in scarce-data regimes.
  - 8: synthetic pretraining or mixing improves matched scratch controls.
  - 8: positive dose-response, replication, relevant slices, and ablation specificity.

Score each subitem as 0%, 50%, or 100% of its points using the thresholds in these notes. **Go** requires:

- no veto;
- at least 85/100 overall;
- at least 70% of points in every domain;
- all critical distribution metrics pass;
- capacity is demonstrated, not extrapolated from nominal parameter count;
- utility has the same sign on at least two of three real-person draws and mean gain exceeds 0.03 MARD.

Decision classes:

- **Stop:** any veto, score below 70, or capacity below 10% of target.
- **Revise and repeat pilot:** score 70–84, or one non-safety domain below 70%.
- **Generate a 5–10M-row rehearsal only:** score at least 85 but final capacity or utility dose-response remains uncertain.
- **Generate 132M incrementally:** all go conditions pass, the 5–10M rehearsal preserves metrics, and the generation plan writes independently auditable shards rather than one unchecked file.

### Gaps

- The weighting reflects this project's forecasting goal. A simulator intended only for controller stress testing would weight physiological challenge validity more heavily and forecasting utility less heavily.
- Confidence limits for the 0.03-MARD criterion should be estimated from the actual person-bootstrap variability of the selected scratch model.

## How should downstream utility be tested causally?

### Takeaway

The causal estimand is the change in performance on untouched real people caused only by adding synthetic data. Use matched scratch-model controls, several scarce-real-data regimes, a synthetic dose-response curve, and ablations that remove physiology while preserving easy confounders.

### Cited Findings

- TSTR evaluates whether predictive structure learned from synthetic data transfers to held-out real data. [Esteban, Hyland, and Rätsch, 2017](https://ar5iv.labs.arxiv.org/html/1706.02633)
- TimeGAN separately measures discriminability and train-synthetic/test-real predictive error, emphasizing that fidelity and usefulness are different desiderata. [Yoon, Jarrett, and van der Schaar, 2019](https://www.vanderschaar-lab.com/papers/NIPS2019_TGAN_Main.pdf)
- A recent benchmark of synthetic tabular data found insufficient general evidence that synthetic generation improves ML training outside limited use cases, reinforcing the need for matched downstream controls rather than assuming augmentation helps. [Manousakas and Aydöre, 2024](https://dmlr.ai/assets/accepted-papers/98/CameraReady/main.pdf)
- In this repository, pretraining was worth about 0.24 MARD against smaller scratch models but nothing against TFT or ConvTransformer at equal long context; the prior CITRAS synthetic-pretraining tie is therefore not evidence that scratch pretraining cannot help. [Repository competition lessons](../../../COMPETITION_LESSONS.md); [Repository synthetic plan](../../../synthetic/PLAN.md)

### Inferences

Freeze architecture, optimizer, loss, context, forecast horizons, early stopping rule, real-person splits, and seeds before generating utility results. The main model should be the repository's scratch ConvTransformer; one simpler tree or TCN can test whether results are architecture-specific.

Use these real-data regimes:

1. Three independent 27-person training draws already defined in the repository.
2. At least three 100-person draws.
3. A medium regime such as 25% of available training people.
4. Full real training people only as a boundary condition, not the primary place to expect gains.

Keep the same untouched real tuning and test people for all arms. Report 30/60/90/120-minute MARD, with 60-minute and the four-horizon mean prespecified as co-primary outcomes. Report person-bootstrap intervals and slices for baseline below 70, after recorded carbohydrate, after insulin, severe hyperglycemia, delivery mode, and high missingness.

Required arms:

- **R:** real only, random initialization.
- **S:** synthetic only, tested on real people (TSTR).
- **S→R:** synthetic pretraining followed by real fine-tuning.
- **R+S:** mixed batches, with identical numbers of real examples and optimizer updates as R.
- **R-repeat:** real-only control with repeated/oversampled real windows to match the number of updates in R+S. This separates new information from extra optimization.
- **S-marginal:** synthetic channels independently time-shuffled within person/day or generated from matched marginals. This preserves easy marginal and compute effects while destroying physiology.
- **S-event-shuffled:** keep CGM and marginal event counts but shift meal/insulin times. A real gain should fall when causal timing is destroyed.
- **S-person-shuffled:** shuffle person parameters or person labels. This tests whether benefit comes from meaningful virtual-patient structure.
- **Future-leak sentinel:** intentionally include one known future controller channel in an isolated diagnostic run. It should show an implausibly large gain and must never be mixed with legitimate arms; this verifies the leakage detector and feature cutoff.

Synthetic dose response:

- For each scarce-real regime, train S→R and R+S at nested qualified sizes: 0.125×, 0.25×, 0.5×, 1×, 2×, and 4× the pilot.
- Select whole virtual people and cap each at measured \(D_{\text{sat}}\); do not obtain a larger dose by repeating windows.
- Use at least two training seeds for a candidate and all three real-person draws for 27- and 100-person regimes.
- A utility pass requires mean improvement over R greater than 0.03 MARD, the same sign on at least two of three person draws, no clinically important slice worsened by more than 0.03, and a person-bootstrap 95% interval excluding zero on the pooled prespecified contrast.
- A capacity/utility pass additionally requires a non-flat dose response: at least two successive dose increases improve mean MARD before the curve plateaus. If only the first small dose helps, the useful corpus capacity ends there.
- TSTR should beat persistence at 60 minutes. It need not match a real-only model, but if it is worse than persistence the simulator has not preserved the forecasting relation.

No-future-leakage checks:

- Construct every window with features at times \(\le t_0\) and targets \(>t_0\).
- Estimate virtual- or real-person parameters only from records strictly before \(t_0\).
- Do not expose planned meals, future boluses, or future basal unless the deployment contract genuinely supplies them; controller-derived future insulin is forbidden.
- Unit-test temporal cutoffs, then run feature permutation and time-reversal sentinels.
- Split by person before window creation and deduplicate across partitions in raw and embedding space.

Interpretation:

- If S looks realistic but S→R and R+S miss, distribution fit did not translate into forecast utility.
- If S→R helps but S-marginal or S-event-shuffled helps equally, the effect is extra optimization, regularization, or marginal exposure rather than mechanistic physiology.
- If benefit appears only for 27 people and vanishes at 100, claim scarce-data utility, not general utility.
- If only a rare-event slice improves, claim targeted augmentation and generate only enough qualified rare-event episodes, not a 132M-row general corpus.

### Gaps

- The exact number of seeds needed for a narrow confidence interval depends on observed training variance; two seeds are a minimum confirmation, not a universal guarantee.
- Synthetic-only TSTR may be sensitive to architecture and normalization mismatch, so it is diagnostic rather than the sole utility gate.

## What staged experiment can reject an inadequate model cheaply?

### Takeaway

The current generator is a **no-go for a 132M-row file**. It has useful pilot evidence and approximately a 30-day within-person horizon, but it has not demonstrated enough distinguishable virtual people, long-stay capacity, joint realism, or scratch-model utility.

### Cited Findings

- On a 16-person, 36-day v5 probe, all nine current gate medians passed; within-person daily-mean SD rose to 15.8 mg/dL, lag 1 reached 0.34, but day-to-day TAR>250 scatter reached only 53% of real and fortnight-mean wander 0.31 versus real 0.41. [Repository long-stay evidence](../../../synthetic/LONG_STAY.md)
- On eight people over 110 days, the energy-distance curve reached the repository floor by the 30-day checkpoint and continued downward through 90 days. The repository therefore limits the supported 180-user corpus to 1,555,200 rows pending a second-calendar test. [Repository long-stay evidence](../../../synthetic/LONG_STAY.md)
- The v6 year-long climate probe failed two of nine metrics, and within-winter distance was already at its floor by 14 days; January versus July differed mildly, but a second winter matched the first. [Repository long-stay evidence](../../../synthetic/LONG_STAY.md)
- V4 physiological jitter did not create distinguishable users, and the current behavior/patient grid was estimated at roughly 120–180 effective users rather than thousands. [Repository variability study](../../../synthetic/VARIABILITY.md)
- The existing embedding comparison is one-way and explicitly non-gating in the plan. [Repository synthetic plan](../../../synthetic/PLAN.md); [Repository embedding implementation](../../../../src/jepa_embed/compare.py)
- The prior synthetic-pretraining result was a tie in a pretrained model and does not satisfy the proposed scratch-model utility gate. [Repository synthetic plan](../../../synthetic/PLAN.md)

### Inferences

Run the following stages and stop at the first failure.

1. **Stage 0 — model and leakage qualification; no cohort file**
   - Freeze real calibration/audit/utility people and all event definitions.
   - Complete structural/practical identifiability, parameter-prior, challenge-scenario, and feature-cutoff checks.
   - Cost: parameter sweeps and short scenarios only.
   - Stop if any retained patient is implausible or proposed diversity axes are observationally null.

2. **Stage 1 — smoke cohort: 16–30 people × 36 days, under 0.4M rows**
   - Run the existing nine metrics, hierarchy metrics, solver audit, duplicate audit, event-response sign checks, and lag/spectrum smoke tests.
   - Stop if the nine-metric gate fails, any critical hierarchy ratio is outside 0.70–1.30, C2ST AUC exceeds 0.75, or numerical/physiology hard gates fail.
   - The existing v5 result is encouraging here but not a complete pass because TAR>250 variability and fortnight wander remain low.

3. **Stage 2 — distribution audit: 80–200 people × 60 days, 1.4–3.5M rows**
   - Run the full marginal, temporal, cross-channel, missingness, hierarchy, event, MMD/energy, and C2ST suite on untouched audit people.
   - Run bidirectional embedding coverage with matched sizes.
   - Stop unless at least 90% of distances have \(R_m\le1.25\), critical upper bounds are below 1.50, overall C2ST AUC is at most 0.60, and coverage thresholds pass.

4. **Stage 3 — long-stay capacity: 12–24 representative people × 365 days, 1.3–2.5M rows**
   - Measure ordinary, rolling-origin, and season-matched saturation; ESS; entropy; and second-calendar separation.
   - Stop crediting days at \(D_{\text{sat}}\). Do not increase seasonal amplitudes merely to force novelty if realism worsens.
   - Current v5/v6 evidence places \(D_{\text{sat}}\) near 30 days and shows that one annual sine does not support a useful year.

5. **Stage 4 — virtual-population coverage: at least 500 candidate users × \(D_{\text{sat}}\)**
   - Cluster candidates into observable equivalence classes using physiology, behavior, event-response, and embedding distances.
   - Count only classes that pass individual plausibility and same-cell distinctness tests.
   - Extrapolate no farther than the sampled design: Latin-hypercube points are not distinct users if outputs collapse.
   - Stop the 132M plan unless the qualified design can actually supply the exact ceiling of users required by measured \(D_{\text{sat}}\). At the current 30-day result that is 15,368 distinguishable users, far beyond the current 120–180-cell estimate.

6. **Stage 5 — causal utility pilot: 0.1M to roughly 5M qualified rows**
   - Run scratch-model R, S, S→R, R+S, update-matched, marginal-shuffled, event-shuffled, and person-shuffled arms.
   - Start with the three 27-person real draws, then 100-person draws only if a candidate clears the 0.03-MARD rule.
   - Stop if all qualified synthetic arms miss, if ablations retain the gain, or if the dose-response plateaus before the claimed capacity.

7. **Stage 6 — 5–10M-row rehearsal**
   - Generate independent shards with parameter/seed manifests and per-shard duplicate, fidelity, event, and coverage summaries.
   - Train the next dose-response checkpoint and compare aggregate metrics with Stage 2.
   - Stop if metrics drift, duplicates rise, coverage stops expanding, or real-person utility plateaus.

8. **Stage 7 — incremental 132M generation**
   - Proceed only after score at least 85/100, no vetoes, exact capacity arithmetic passes, and utility is replicated.
   - Continue shard-level audits and stop when marginal coverage or forecast utility saturates, even if the requested byte/row target has not been reached.

Immediate repository verdict:

- **Distribution fit:** provisional partial pass. The nine-metric medians can pass, but joint temporal, treatment-tail, missingness, and event-conditioned gates are incomplete.
- **Corpus capacity:** fail for 132M. Measured support is about 30 useful days and roughly 120–180 effective current grid users; the second-calendar test is absent.
- **Physiological population:** partial. The base model is established for a narrower controller-testing purpose, but current jitter does not produce thousands of observable patients.
- **Forecast utility:** unproven. The earlier pretrained-model tie is not the required scratch-model causal test.
- **Decision:** do not generate the 132,772,529-row file. Run Stages 0–3 and the second-calendar/coverage tests first; if the 30-day/low-hundreds ceiling persists, cap the non-repetitive corpus near the measured low-millions range and test targeted utility there.

### Gaps

- The current uncommitted v5/v6 changes have not been subjected to a 200–500-person full gate.
- No real-audit-calibrated C2ST, bidirectional coverage, entropy, or forecast-learning saturation result exists yet.
- The 132M target may not be scientifically necessary. If utility saturates at a much smaller corpus, the correct output is the smaller qualified corpus.
