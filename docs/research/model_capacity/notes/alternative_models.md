# Alternative synthetic glucose models

## Bottom-line comparison for long synthetic cohorts

### Takeaway

No published simulator establishes that it can autonomously generate realistic 90–365-day, five-minute CGM/insulin/carbohydrate corpora for hundreds or thousands of distinct people. The strongest defensible route is therefore modular: use a validated physiological core and virtual-population method, add explicitly validated day-to-day latent-state processes and a realistic behavior/therapy layer, then reject or reweight subjects and longitudinal runs against held-out real-data distributions. For an open Python-first pipeline, py-mgipsim is the lowest-friction starting point; OHSU VPP and Cambridge/Hovorka stochastic e-cloning provide stronger precedents for scalable population generation, while licensed UVA/Padova S2017 is the best benchmark rather than the most practical corpus engine.

### Cited Findings

- UVA/Padova S2017 has 300 fixed virtual subjects, validated intraday insulin-sensitivity variability and dawn phenomenon, but its stated domain extension is from a single meal to a single day—not to months of free-living simulation. Visentin et al., “The UVA/Padova Type 1 Diabetes Simulator Goes From Single Meal to Single Day,” *Journal of Diabetes Science and Technology* 2018;12(2):273–281, DOI 10.1177/1932296818757747 — [primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5851236/).
- The Cambridge environment was validated at the population level against an overnight closed-loop study and published parameters for only 18 synthetic subjects. Wilinska et al., “Simulation Environment to Evaluate Closed-Loop Insulin Delivery Systems in Type 1 Diabetes,” *Journal of Diabetes Science and Technology* 2010;4(1):132–144, DOI 10.1177/193229681000400117 — [primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC2825634/).
- Cambridge stochastic “e-cloning” estimates a joint posterior over fixed and time-varying parameters with Bayesian MCMC, but its demonstration used data from 12 young subjects rather than proving population fidelity at thousand-person or year-long scale. Haidar et al., “Stochastic Virtual Population of Subjects With Type 1 Diabetes for the Assessment of Closed-Loop Glucose Controllers,” *IEEE Transactions on Biomedical Engineering* 2013;60(12):3524–3533, DOI 10.1109/TBME.2013.2272736 — [PubMed](https://pubmed.ncbi.nlm.nih.gov/23864149/).
- OHSU’s open VPP paper explicitly aims to generate an unlimited number of subjects by statistically sampling selected sensitivity parameters; the accepted sets reported were 99 single-hormone and 90 dual-hormone virtual patients, validated against 20 adults over 3.5-day scenarios. Resalat et al., “A Statistical Virtual Patient Population for the Glucoregulatory System in Type 1 Diabetes With Integrated Exercise Model,” *PLOS ONE* 2019;14(7):e0217301, DOI 10.1371/journal.pone.0217301 — [primary paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301).
- py-mgipsim is a Python, vectorized/JIT implementation with a 20-person cohort, multiple daily injection, pump and hybrid closed-loop therapy, meal-counting uncertainty, and stochastic meal/activity timing. Siket et al., “py-mgipsim: An Open-Source Python Library for Simulating Type 1 Diabetes With Diverse Meals and Physical Activities,” *Journal of Diabetes Science and Technology* 2025, DOI 10.1177/19322968251328664 — [primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11926810/).
- A 12-week Cambridge hierarchical Bayesian study found day-to-day parameter variability of 38–79% for insulin sensitivity and 27–48% for time-to-peak insulin action, showing that fixed-subject parameters plus event randomness are not sufficient for realistic longitudinal data. Ruan et al., “A Bayesian Approach to Modelling the Glucose–Insulin Relationship and its Day-to-Day Variability in Type 1 Diabetes,” *IEEE Journal of Biomedical and Health Informatics* 2017;21(3):700–708 — [Cambridge manuscript](https://www.repository.cam.ac.uk/bitstreams/7cdc9336-46b0-4233-9103-1c9b6462eabe/download).

### Inferences

- **Best open engineering base:** py-mgipsim, because it is already Python-native, vectorized across cohorts, exposes meals/activity/therapy, and can export model states; its 20 supplied patients are not themselves enough, so the first research task must be a defensible cohort generator and acceptance procedure rather than merely looping those 20 profiles [primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11926810/).
- **Best open population-method precedent:** Cambridge stochastic e-cloning, optionally paired with the Hovorka exercise extensions, because sampling a joint posterior preserves parameter dependence and uncertainty better than independent parameter jitter [Haidar et al.](https://pubmed.ncbi.nlm.nih.gov/23864149/).
- **Best open validation precedent:** OHSU VPP, because the authors publish generation, physiological matching, acceptance, exercise, circadian variation, and clinical-controller comparison in one reproducible model family [Resalat et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301).
- **Best benchmark if licensing is acceptable:** UVA/Padova S2017. It should be used to benchmark distributions and short scenarios, not treated as evidence that 300 fixed subjects yield realistic year-long ML corpora [Visentin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5851236/).
- **Best high-upside hybrid:** fit person-specific or phenotype-specific posterior models with ReplayBG or a physiology-constrained neural twin, then add constrained slow latent dynamics. Neither currently proves stable, calibrated 90–365-day free-running generation, so this is a research option, not the default [ReplayBG paper](https://doi.org/10.1109/tbme.2023.3286856); [T1DSim_AI paper](https://doi.org/10.1007/s00521-026-12018-x).

### Gaps

- No located primary paper validates any candidate on joint multi-month distributions of CGM, insulin, carbohydrate records, missingness, therapy changes, illness, stress, exercise, sensor replacement, and within-person drift.
- No located study demonstrates that scaling a validated virtual population from tens or hundreds to thousands preserves real-world tails, cross-variable correlations, and subject-level identifiability.
- Published controller-safety validations generally test specific interventions and short horizons; they do not validate a simulator as a source of unbiased ML pretraining data.

## Later UVA/Padova generations and access

### Takeaway

The meaningful public generations are S2013 and S2017 (published in 2018). Searches did not identify a distinct public “S2018” or “S2020” generation; 2020 publications describe added routes such as intraperitoneal insulin, not a new generally obtainable release. Current T1DMS access is licensed/requested and MATLAB-dependent; simglucose remains an MIT-licensed Python reimplementation of the older S2008 model and does not inherit later physiology.

### Cited Findings

- S2013 adds nonlinear insulin-dependent glucose utilization in hypoglycemia; endogenous glucagon secretion, kinetics, and delayed stimulation of endogenous glucose production; improved clinically defined carbohydrate ratio and correction factor; and a refined virtual-subject generation strategy. Dalla Man et al., “The UVA/PADOVA Type 1 Diabetes Simulator: New Features,” *Journal of Diabetes Science and Technology* 2014;8(1):26–34, DOI 10.1177/1932296813514502 — [primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4454102/).
- S2013 was compared with 96 postmeal profiles from 24 people and better reproduced observed hypoglycemia and standard outcomes than S2008. Visentin et al., “The University of Virginia/Padova Type 1 Diabetes Simulator Matches the Glucose Traces of a Clinical Trial,” *Diabetes Technology & Therapeutics* 2014;16(7):428–434, DOI 10.1089/dia.2013.0378 — [primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4074748/).
- S2017 adds time-varying within-day insulin sensitivity with inter- and intrasubject variability, dawn phenomenon, time-varying basal requirements and meal-specific carbohydrate ratios, updated subcutaneous fast-acting analog pharmacokinetics, intradermal and inhaled insulin models, and new CGM/SMBG error models. It retained 100 adults, 100 adolescents, and 100 children sampled from a joint parameter distribution — [Visentin et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5851236/).
- The paper explicitly says S2008 and S2013 do not support the required multiple-day realism and frames S2017 as extending validity to 24-hour scenarios. Physical activity and illness are named as desirable daily influences, but they are not reported as implemented S2017 modules — [Visentin et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5851236/).
- FDA acceptance was for a specified preclinical-testing role: approximating human glucose/insulin utilization, interstitial sensor performance, and subcutaneous insulin delivery for insulin treatments and artificial-pancreas algorithms. The simulator’s developers caution that good in-silico control performance does not guarantee in-vivo performance. Kovatchev et al., “Developing the UVA/Padova Type 1 Diabetes Simulator: Modeling, Validation, Refinements, and Utility,” *Journal of Diabetes Science and Technology* 2023;18(2):294–302, DOI 10.1177/19322968231199496 — [review by simulator developers](https://pmc.ncbi.nlm.nih.gov/articles/PMC10658679/).
- The Epsilon Group advertises simulation services using the FDA-accepted 300-subject population and describes T1DMS as research/product-development software; this is service/licensing evidence, not an open-source distribution — [official provider site](https://tegvirginia.com/diabetes-simulation/).
- A reseller describes a permanent single-user T1DMS license requiring MATLAB/Simulink and Curve Fitting Toolbox; exact price and rights require inquiry, so availability must not be represented as free or open — [license listing](https://www.unipos.net/products/uva-padova-t1dms/).
- The 2023 UVAPadovaAPI supplies Python and REST interfaces but requires a working MATLAB installation and the academic UVA/Padova simulator; the authors report significant runtime overhead from MATLAB Engine and state that the interface does not expose all MATLAB functionality. Siket et al., 2023 IEEE SAMI, DOI 10.1109/SAMI58000.2023.10044485 — [paper](https://doi.org/10.1109/sami58000.2023.10044485); [official repository](https://github.com/neurodiab/uvapadovaapi).
- simglucose includes 30 fixed S2008-derived patients, random/custom scenarios and multiprocessing; its source is MIT licensed. It is not S2013/S2017 — [official repository](https://github.com/jxx123/simglucose); [license](https://github.com/jxx123/simglucose/blob/master/LICENSE).
- A 2020 Padova record concerns incorporation of intraperitoneal insulin delivery; it does not establish a public “S2020” package — [University of Padova record](https://www.research.unipd.it/handle/11577/3378020).

### Inferences

- **Physiology:** S2017 is materially richer than simglucose for hypoglycemia, counterregulation, circadian response, insulin route/analog, and sensor error, but still lacks demonstrated exercise, illness, stress, and months-long adaptation [Dalla Man et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4454102/); [Visentin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5851236/).
- **Cohort diversity:** Its 300 subjects are defensible for short in-silico trials because vectors are drawn from a joint distribution and population outputs were clinically checked. Replaying these same 300 for many randomized years gives more trajectories, not more metabolic identities [Visentin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5851236/).
- **Observability:** The licensed simulator can output BG/sensor signals, insulin, carbohydrate and internal states, making five-minute forecasting export straightforward in principle; however, public API access and throughput are constrained by MATLAB and licensing [API paper](https://doi.org/10.1109/sami58000.2023.10044485).
- **Integration effort:** medium/high for licensed S2017 through MATLAB Engine; low for simglucose, but simglucose is precisely the older limited core the project is trying to move beyond.

### Gaps

- Public sources do not identify the exact current academic-versus-commercial feature set, fees, redistribution rights, automation limits, or whether S2017 source/parameter covariance is included in every offered license.
- No official public source found calls the current release “S2018” or “S2020.” The defensible name is S2017, published in 2018.
- No evidence was found that FDA acceptance covers synthetic-data generation for forecasting-model pretraining.

## Cambridge/Hovorka family and implementations

### Takeaway

Hovorka is the most adaptable open mathematical family: its core is compact enough to implement, its compartments map cleanly to past-only CGM/insulin/carbohydrate data, and there are credible population and exercise extensions. The crucial advantage is not the base equations but the published Bayesian population methods and measured day-to-day variability. The drawback is fragmentation: there is no single official, maintained, permissively licensed Cambridge package combining the validated population, exercise, sensors, behavior and long-horizon drift.

### Cited Findings

- The Cambridge simulation environment comprises a glucose-regulation model, glucose-measurement model, and insulin-delivery model; users can define protocols, populations and outcome measures. Its published set contains 18 subjects and was validated against an overnight clinical study — [Wilinska et al. 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2825634/).
- The core Hovorka meal module is a two-compartment stomach/small-intestine absorption model with carbohydrate bioavailability and one absorption time constant; it is simpler than Dalla Man’s nonlinear gastric-emptying model. Jørgensen et al., “Mathematical Meal Models for Simulation of Human Metabolism,” 2023 preprint — [review and equations](https://doi.org/10.48550/arxiv.2307.16444).
- Stochastic e-cloning combines physiological priors and experimental data to estimate a joint posterior over time-invariant and time-varying parameters by MCMC. It demonstrated unbiased fit and physiologically plausible estimates using 12 young participants — [Haidar et al. 2013](https://pubmed.ncbi.nlm.nih.gov/23864149/).
- A later hierarchical Bayesian Cambridge model fit 12 weeks of CGM, insulin and meal data from eight adults and quantified large day-to-day variability in insulin sensitivity and insulin-action timing — [Ruan et al. manuscript](https://www.repository.cam.ac.uk/bitstreams/7cdc9336-46b0-4233-9103-1c9b6462eabe/download).
- Deichmann et al. developed a modular exercise model capturing acute glucose uptake/production changes, glycogen depletion/replenishment and prolonged post-exercise insulin-sensitivity effects; the model was designed to allow replacement of insulin and meal submodels. “A Comprehensive Model of Glucose–Insulin Regulation Including Acute and Prolonged Effects of Physical Activity in Type 1 Diabetes,” *PLOS Computational Biology* 2023;19(2):e1010774 — [full preprint](https://www.biorxiv.org/content/10.1101/2021.06.09.447693v1.full).
- py-mgipsim’s default extended Hovorka model provides a Python route to the family and incorporates diverse meals, physical activity and physiological variables, but distributes only 20 identified virtual patients — [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11926810/); [official repository](https://github.com/illinoistech-itm/py-mgipsim).
- The recent `dtu-mt-patient-generator` repository combines the 10-state Hovorka core with eight Deichmann exercise states, scenario overlays, dawn/cortisol effects and a rejection pipeline, but it was created in 2026 and has no located peer-reviewed validation; it should be treated as an experimental implementation, not evidence — [repository](https://github.com/federicomarra/dtu-mt-patient-generator).
- Searches found no maintained native-R Hovorka simulator with a validated population. One R workflow calls Python simglucose, which is not an independent R model — [T1DM_qlearning repository](https://github.com/FredericLoge/T1DM_qlearning).
- `iglu` is a GPL-2 R package for analysis and visualization of existing CGM data, not a metabolic simulator or virtual-population generator. Its required columns are subject ID, timestamp and glucose — [CRAN reference](https://cran.r-project.org/web/packages/iglu/refman/iglu.html); [PLOS ONE package paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0248560).

### Inferences

- **Physiology coverage:** core Hovorka handles glucose distribution, renal loss, endogenous production, insulin absorption/action, and simple gut absorption; credible extensions can add exercise and sensors. Illness/stress require new latent effects on insulin sensitivity, endogenous glucose production and behavior, with independent validation [Wilinska et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2825634/); [Deichmann preprint](https://www.biorxiv.org/content/10.1101/2021.06.09.447693v1.full).
- **Cohort scale:** e-cloning can draw arbitrarily many posterior samples, but effective diversity remains bounded by the source cohort and posterior geometry; 1,000 samples are not equivalent to evidence from 1,000 people [Haidar et al.](https://pubmed.ncbi.nlm.nih.gov/23864149/).
- **Longitudinal nonstationarity:** the 12-week hierarchical study gives the strongest directly relevant parameter-drift evidence among the located mechanistic models; it should inform a slow latent-state layer rather than daily independent redraws [Ruan et al.](https://www.repository.cam.ac.uk/bitstreams/7cdc9336-46b0-4233-9103-1c9b6462eabe/download).
- **Observability:** internal states are available in open implementations, while exported five-minute CGM should be generated through a separate interstitial/sensor error model to avoid treating plasma glucose as noise-free CGM [Wilinska et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2825634/).
- **Integration:** medium for implementing a coherent Python stack from published components; low/medium if py-mgipsim is adopted and extended. A native R simulator is not warranted merely because downstream evaluation may use `iglu`.

### Gaps

- The original Cambridge 18-subject environment’s complete licensing and officially supported source distribution were not located.
- No located implementation unifies stochastic e-cloning, the 12-week hierarchical model, modern exercise, realistic sensor artifacts, and long-horizon behavioral schedules.
- Evidence for anaerobic/resistance exercise, illness and psychological stress remains much weaker than for moderate aerobic exercise.

## OHSU VPP and mGIPsim/py-mgipsim

### Takeaway

These are the two strongest openly inspectable alternatives for extension. OHSU has the better published virtual-population and clinical matching story; py-mgipsim has the better Python integration and multivariable activity/therapy engineering. A hybrid that ports or re-estimates OHSU-style accepted joint parameter sampling inside py-mgipsim is more defensible than selecting either package unchanged.

### Cited Findings

- OHSU single-hormone VPP has eight differential equations for insulin kinetics/dynamics and carbohydrate absorption; dual-hormone VPP has 13 equations adding glucagon kinetics/dynamics. Insulin and glucagon sensitivity parameters are statistically sampled from normal distributions — [Resalat et al. 2019](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301).
- OHSU generated candidate subjects and excluded implausible or unsafe responses; its reported final populations were 99 single-hormone and 90 dual-hormone subjects. Validation matched 20 virtual twins to 20 clinical participants by weight and total daily insulin requirement, then ran the same controller and 3.5-day meal/exercise scenarios — [Resalat et al. 2019](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301).
- OHSU includes an aerobic exercise model and introduced five-minute circadian insulin-sensitivity variation plus a CGM noise model in validation simulations — [Resalat et al. 2019](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301).
- The OHSU MATLAB source is publicly downloadable, but the repository page did not expose a software license; the article’s CC BY license does not automatically license repository code — [repository](https://github.com/petejacobs/T1D_VPP); [article/data statement](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301).
- py-mgipsim is explicitly described by its authors as open source under a copyleft license, offers CLI/GUI/programmatic interfaces, vectorizes over the cohort, and is JIT compiled. It supports stochastic meal/activity times, carbohydrate-counting uncertainty, and scenario/state export — [Siket et al. 2025](https://doi.org/10.1177/19322968251328664).
- The original MATLAB mGIPsim exposes glucose plus heart rate, energy expenditure and other physiological variables; users choose from 20 subjects and can randomize meal/exercise time, amount, duration and intensity over windows, which the authors call important for long-duration simulations — [MathWorks technical article with IIT developers](https://www.mathworks.com/company/technical-articles/developing-a-simulator-and-multivariable-control-algorithms-for-artificial-pancreas-systems.html).
- py-mgipsim’s paper does not claim FDA acceptance or validation as an ML-corpus generator; it positions the software for preclinical technology simulation — [Siket et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11926810/).

### Inferences

- **OHSU assessment:** physiology 4/5 for insulin/glucagon/exercise but simpler meals than UVA; population 4/5 because generation and acceptance are published; longitudinal 2/5 because validation is 3.5 days; observability 4/5; integration 2/5 because MATLAB and absent explicit repository license need resolution [Resalat et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301).
- **py-mgipsim assessment:** physiology 4/5 for open multivariable work; population 2/5 because only 20 supplied people; longitudinal 3/5 because schedules can be stochastic but biological drift is not established; observability 5/5; integration 5/5 for the Python target [Siket et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11926810/).
- OHSU’s use of independent normal sampling for selected sensitivities is more transparent than arbitrary jitter but may underrepresent nonlinear covariance and phenotype clusters. Re-estimating a joint posterior from real longitudinal data would be stronger [Resalat et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301); [Haidar et al.](https://pubmed.ncbi.nlm.nih.gov/23864149/).

### Gaps

- The exact py-mgipsim software license text was not exposed by the search result; verify the repository `LICENSE` before integration or redistribution.
- OHSU source-code reuse rights require clarification because a public repository without an explicit license is not the same as permissively licensed code.
- Neither paper validates hundreds of days per subject or behavior under illness/stress.

## Dalla Man meal model, Sorensen, and minimal models

### Takeaway

Dalla Man is a strong replaceable meal-absorption module, not a ready T1D cohort generator. Revised Sorensen is physiologically rich but lacks a modern validated virtual-population distribution and would be expensive to identify robustly. Bergman/minimal models are useful for estimating compact physiological indices or as identifiable digital-twin cores, but too low-dimensional to be the sole generator of realistic free-living corpora.

### Cited Findings

- Dalla Man’s 2007 integrated meal model was built from a 204-person triple-tracer dataset and models meal appearance, gastric emptying, endogenous glucose production, glucose utilization, insulin secretion and clearance. It was developed for normal humans and extended on a smaller type-2-diabetes dataset; it is not by itself a T1D pump/CGM virtual population. Dalla Man, Rizza, and Cobelli, “Meal Simulation Model of the Glucose–Insulin System,” *IEEE Transactions on Biomedical Engineering* 2007;54(10):1740–1749, DOI 10.1109/TBME.2007.893506 — [paper](https://doi.org/10.1109/tbme.2007.893506); [author-hosted PDF](https://www.isbgroup.eu/files/Dalla%20Man%202007.pdf).
- The Dalla Man meal structure includes nonlinear gastric emptying and separate solid/liquid stomach and intestinal processes, making it richer than Hovorka’s two linear gut compartments — [meal-model review](https://doi.org/10.48550/arxiv.2307.16444).
- A textual Dalla Man implementation is available through the Sund toolbox and MathWorks supplies a SimBiology translation, but these are implementations of the mean physiological model rather than validated T1D cohort samplers — [Sund implementation](https://isbgroup.eu/sund-toolbox/2.2.2/examples/published/herrgardh_2023/DallaMan_2007.txt); [MathWorks example](https://www.mathworks.com/help/simbio/ug/simulating-the-glucose-insulin-response.html).
- Revised Sorensen contains 22 mostly nonlinear differential equations and about 135 parameters, with glucose compartments for brain, heart/lungs, liver, gut, kidney and periphery plus insulin and glucagon. The 2020 revision corrected prior equation/parameter errors and added gastrointestinal absorption. Panunzi et al., “A Revised Sorensen Model: Simulating Glycemic and Insulinemic Response to Oral and Intra-Venous Glucose Load,” *PLOS ONE* 2020;15(8):e0237215, DOI 10.1371/journal.pone.0237215 — [primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7428140/).
- The revised Sorensen implementation is downloadable as MATLAB from the authors’ site, but the paper describes a model/implementation, not an empirically accepted joint distribution of T1D virtual subjects — [Panunzi et al.](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0237215).
- Bergman’s minimal model is primarily an IVGTT identification model. Its coupled form is a severely ill-posed inverse problem, and some common parameter combinations do not admit a well-defined equilibrium. Andersen and Højbjerre, “A Bayesian Approach to Bergman’s Minimal Model,” *Machine Learning* 2003;50:119–145 — [paper](https://proceedings.mlr.press/r4/andersen03a/andersen03a.pdf).
- MINMOD can artifactually infer lower insulin sensitivity under some high acute-insulin-response conditions, demonstrating that a compact parameter can absorb unmodeled physiology. Morettini et al., “When MINMOD Artifactually Interprets Strong Insulin Secretion as Weak Insulin Action,” *Frontiers in Physiology* 2021;12:601894 — [paper](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2021.601894/full).

### Inferences

- **Dalla Man:** adopt its meal module if meal composition/size-dependent absorption is a major source of forecast diversity. It needs a T1D insulin/action core, parameter distributions, CGM model and behavior layer before it becomes a corpus generator [Dalla Man et al.](https://doi.org/10.1109/tbme.2007.893506).
- **Sorensen:** useful as a structural stress-test or source of mechanistic modules, but “135 parameters” is a liability unless most are fixed from literature and a small identifiable subset is sampled jointly. Otherwise many different parameter vectors can yield similar glucose traces [Panunzi et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7428140/); [identifiability review](https://pmc.ncbi.nlm.nih.gov/articles/PMC6134618/).
- **Bergman/minimal:** reject as the sole large-corpus engine. Retain only for parameter estimation, phenotype stratification or a constrained low-order hybrid where residual dynamics are learned from data [Andersen and Højbjerre](https://proceedings.mlr.press/r4/andersen03a/andersen03a.pdf).

### Gaps

- No validated, openly licensed Sorensen T1D population generator with accepted parameter distributions was located.
- No direct evidence was found that replacing Hovorka’s meal module with Dalla Man improves long-horizon five-minute forecasting pretraining.

## OpenAPS, Loop, GlucoSym, T1DMS terminology, and weak alternatives

### Takeaway

OpenAPS/Loop-related projects are valuable therapy and behavior layers, not substitutes for a validated metabolic population. GlucoSym is inspectable and easy to call but is explicitly work in progress and lacks primary validation evidence. “T1DMS” usually denotes UVA/Padova software rather than a separate model. These tools should not displace the shortlist’s physiological cores.

### Cited Findings

- Tidepool’s data-science simulator is a BSD-2-Clause Python simulator built for Tidepool Loop risk analysis, performance evaluation and settings optimization; its README describes controller/patient interactions but does not present a validated metabolic virtual-population generator — [official repository](https://github.com/tidepool-org/data-science-simulator).
- PyLoopKit is a BSD-2-Clause Python port of LoopKit calculations, and LoopAlgorithmToPython exposes Swift Loop predictions through a C/Python interface. These implement dosing/prediction logic, not independent human physiology — [PyLoopKit](https://github.com/tidepool-org/PyLoopKit); [LoopAlgorithmToPython](https://github.com/tidepool-org/LoopAlgorithmToPython).
- An existing Loop-to-UVA interface explicitly connects PyLoopKit to the licensed MATLAB UVA/Padova simulator, illustrating that Loop provides the controller while UVA provides the patient — [Loop Simulator Interface](https://github.com/RyanArmiger/Loop-Simulator-Interface).
- GlucoSym is an open-source Node/browser server supporting patient parameter editing, population testing and a five-minute `/dose` interface; its README also calls it a work in progress — [official repository](https://github.com/perceptus/glucosym).
- The available GlucoSym evidence is repository documentation rather than a primary validation paper with a cohort-generation method or clinical distribution comparisons — [official README](https://github.com/Perceptus/GlucoSym/blob/master/README.md).
- The University/provider uses “UVA/Padova T1DMS” for the licensed UVA/Padova Type 1 Diabetes Metabolic Simulator; it is not an additional independent family — [official provider page](https://tegvirginia.com/t1dms/).
- `iglu` is an R analysis toolkit, not a simulator; the open Python mGIPsim successor is `py-mgipsim`, not an R implementation — [iglu CRAN documentation](https://cran.r-project.org/web/packages/iglu/vignettes/iglu.html); [py-mgipsim paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11926810/).

### Inferences

- A realistic synthetic pipeline should reuse Loop/OpenAPS logic to produce causal insulin histories from only currently available/past CGM and logged meals. Future meals or future activity must never be exposed to the forecasting features even if the simulator’s scenario scheduler knows them [Tidepool simulator](https://github.com/tidepool-org/data-science-simulator).
- Controller diversity is necessary: one perfect controller coupled to many physiological subjects creates unrealistically homogeneous insulin behavior. Loop, OpenAPS/oref0, basal-bolus, missed/late bolus and manual corrections should be mixed as latent policies.
- GlucoSym should be excluded from the serious physiological shortlist until its equations, parameter population and outcome distributions are independently validated.

### Gaps

- No peer-reviewed GlucoSym validation or defensible population-sampling paper was located.
- OpenAPS/Loop repositories do not establish realistic patient adherence, logging errors or long-term treatment changes; those require a separate behavioral model.

## Hybrid and personalized digital-twin options

### Takeaway

ReplayBG and newer physiology-constrained neural twins are credible for adding data-derived heterogeneity, but current evidence supports retrospective replay or short-segment fidelity rather than autonomous year-long generation. They are best used to learn residuals/posteriors or phenotype-conditioned parameters around a mechanistic core.

### Cited Findings

- ReplayBG fits a personalized nonlinear glucose–insulin model from CGM, insulin and carbohydrate data using Bayesian/MCMC methods, then replays altered insulin/carbohydrate therapies. It was tested against 100 UVA/Padova virtual subjects in five intervention scenarios and illustrated on two real-data case studies. Cappon et al., “ReplayBG: A Digital Twin-Based Methodology to Identify a Personalized Model From Type 1 Diabetes Data and Simulate Glucose Concentrations to Assess Alternative Therapies,” *IEEE Transactions on Biomedical Engineering* 2023;70(11):3225–3236, DOI 10.1109/TBME.2023.3286856 — [primary paper](https://doi.org/10.1109/tbme.2023.3286856); [Python repository](https://github.com/gcappon/py_replay_bg).
- ReplayBG’s validation ground truth is largely another simulator and retrospective scenario replay, so it does not independently prove realistic months-long generative diversity — [primary paper](https://doi.org/10.1109/tbme.2023.3286856).
- T1DSim_AI uses an ODE-aligned population neural state-space model plus person-specific networks and contextual data. The reported evaluation used two weeks per participant split into five-hour sequences and found equivalent aggregate glucose outcomes across 394 digital twins. Roquemen-Echeverri et al., “A Physiologically-Constrained Neural Network Digital Twin Framework for Replicating Glucose Dynamics in Type 1 Diabetes,” *Neural Computing and Applications* 2026, DOI 10.1007/s00521-026-12018-x — [paper](https://doi.org/10.1007/s00521-026-12018-x).
- T1DSim_AI’s repository license allows use/copy/modify/merge only for a non-profit research institution, hospital or academic university and prohibits redistribution/sale without written permission; it is source-available for restricted research, not a general open-source license — [license](https://github.com/mosqueralopez/T1DSim_AI/blob/main/LICENSE).

### Inferences

- A hybrid residual model can represent sleep, activity, stress proxies and sensor-specific artifacts omitted by the ODE, but unconstrained recursive rollout can drift out of physiological support. Train it on short residuals and constrain long rollouts with state/rate limits and real-data distribution tests [T1DSim_AI](https://doi.org/10.1007/s00521-026-12018-x).
- ReplayBG is strongest for generating counterfactual variants around real days, not new independent people. It may augment rare intervention examples while preserving observed background disturbances [ReplayBG](https://doi.org/10.1109/tbme.2023.3286856).
- Neither model should be the only source of a pretraining corpus until a free-running stability and novelty test demonstrates that trajectories do not copy/recombine training windows and remain calibrated for months.

### Gaps

- No located hybrid paper reports validated 90–365-day recursive rollouts.
- Data-access and privacy constraints may limit training enough digital twins to support public redistribution.

## Virtual-population sampling, acceptance, and why parameter count is insufficient

### Takeaway

Credible virtual people require a joint parameter distribution tied to real observations, structural/practical identifiability analysis, physiological constraints, run-level acceptance, and external distributional validation. More states or parameters increase expressive capacity but can reduce the number of independently observable physiological degrees of freedom.

### Cited Findings

- UVA/Padova creates each subject by drawing a parameter vector from a joint distribution represented by a mean vector and covariance matrix, then derives clinically relevant basal insulin and carbohydrate ratios. This preserves correlation unlike independent range sampling — [Visentin et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5851236/).
- Cambridge stochastic e-cloning samples a joint Bayesian posterior over fixed and time-varying parameters, combining prior physiology with observed data and uncertainty — [Haidar et al. 2013](https://pubmed.ncbi.nlm.nih.gov/23864149/).
- OHSU samples selected high-sensitivity parameters, screens candidate subjects, and validates accepted subjects through weight/total-daily-insulin matching and controller outcomes; this is a concrete generate–accept–validate method, though based on a smaller source cohort — [Resalat et al. 2019](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301).
- In three control-oriented models, sensitivity ranking and collinearity analysis showed that only subsets of parameters were practically identifiable, and insulin sensitivity was not always the most dynamically influential parameter. Moscoso-Vásquez et al., “Identifiability Analysis of Three Control-Oriented Models for Use in Artificial Pancreas Systems,” *Journal of Diabetes Science and Technology* 2018;12(5):937–952, DOI 10.1177/1932296818757703 — [primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6134618/).
- A broader identifiability review found few linear glucose–insulin models simultaneously globally identifiable and observable, and routine data often cannot provide unique parameter solutions even with substantial samples. Moscoso-Vásquez et al., “Identifiability of Control-Oriented Glucose-Insulin Linear Models: Review and Analysis,” *IEEE Access* 2021;9:67821–67840, DOI 10.1109/ACCESS.2021.3076405 — [paper](https://doi.org/10.1109/access.2021.3076405).
- In a six-variable virtual-patient identification study, adding parameters too early degraded estimates through practical non-identifiability and noise; the fifth and sixth parameters often never improved precision. Docherty et al., “The Precision of Identified Variables With Respect to Multivariable Set Size in Glycaemic Data From a Virtual Type 1 Diabetic Patient,” *IFAC-PapersOnLine* 2015;48(20):207–212, DOI 10.1016/j.ifacol.2015.10.119 — [paper](https://doi.org/10.1016/j.ifacol.2015.10.119).
- Identifying a Medtronic virtual-patient model from one day of CGM found only the plasma-glucose diffusion term reliably identifiable, with large errors for several metabolic parameters. Boiroux et al., “Model Identification Using Continuous Glucose Monitoring Data for Type 1 Diabetes,” 2016 — [manuscript](https://backend.orbit.dtu.dk/ws/portalfiles/portal/126444644/0148.pdf).

### Inferences

- **Sloppiness:** correlated parameters can compensate for each other, creating many parameter vectors with nearly identical CGM outputs. Sampling all dimensions independently exaggerates nominal diversity while producing little output diversity or implausible hidden physiology [identifiability analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC6134618/).
- **Non-identifiability:** five-minute CGM plus insulin/carbohydrate histories do not observe plasma insulin, endogenous glucose production, gut flux or tissue uptake separately. A model can fit CGM while those hidden mechanisms are wrong [identifiability review](https://doi.org/10.1109/access.2021.3076405).
- **Plausibility constraints:** acceptance should include fasting steady state, basal/TDI/ICR/ISF ranges, meal response, insulin challenge, exercise response, hypoglycemia recovery, internal mass balance, no numerical instability, and plausible daily glucose metrics. This mirrors the generate-and-screen logic of OHSU and clinically derived UVA parameters [Resalat et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301); [Visentin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5851236/).
- **External validation:** do not only compare marginal TIR or mean glucose. Compare joint distributions of TDI–weight–ICR–ISF, within-person autocorrelation, spectral/circadian structure, meal-response shapes, exercise lag/recovery, event-conditioned forecast errors, hypo duration/recovery, missingness and sensor-error runs.
- **Effective sample size:** report phenotype coverage and nearest-neighbor/output-space novelty, not merely “number of generated patients.” Posterior samples from a 12-person fit may have a nominal N of 10,000 but much lower independent physiological support [Haidar et al.](https://pubmed.ncbi.nlm.nih.gov/23864149/).

### Gaps

- No community-standard acceptance suite exists for synthetic ML corpora.
- Published VPP validations rarely report privacy/memorization risk, output-space effective sample size, or tail-event calibration.

## Longitudinal realism and past-only forecasting integration

### Takeaway

A 90–365-day corpus needs at least three time scales: minute-scale physiology, day-scale routines/parameter variation, and week/month-scale therapy, sensor and health-state transitions. Most simulators cover only the first and parts of the second. All scheduled future events must remain hidden from model features until they occur.

### Cited Findings

- S2017 supports intraday insulin-sensitivity patterns and dawn phenomenon but claims validity at the single-day level — [Visentin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5851236/).
- The Cambridge 12-week study quantifies substantial day-to-day variation in insulin sensitivity and insulin-action timing, supporting a correlated latent daily process rather than fixed parameters or independent daily draws — [Ruan et al.](https://www.repository.cam.ac.uk/bitstreams/7cdc9336-46b0-4233-9103-1c9b6462eabe/download).
- OHSU and py-mgipsim include exercise/activity and stochastic events, but their published validation horizons are short — [Resalat et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301); [Siket et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11926810/).
- UVA’s S2017 paper names illness and physical activity among factors a realistic daily simulator should capture, while the reported implemented additions center on insulin sensitivity, dawn, delivery routes and measurement errors — [Visentin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5851236/).

### Inferences

- A practical Python architecture should separate: `(1)` mechanistic patient state, `(2)` latent slow physiology, `(3)` event/behavior generator, `(4)` therapy/controller, `(5)` device/sensor process, and `(6)` observation/export. This permits component-specific validation and prevents future event leakage.
- Slow states should include correlated insulin sensitivity, meal-absorption phenotype, exercise recovery, menstrual-cycle effects when data support them, acute illness episodes, stress/sleep proxies, weight/fitness drift, pump-site degradation and treatment-setting changes. Unsupported effects should be labeled phenomenological rather than claimed as validated physiology.
- At export time, carbohydrate should appear only when logged/consumed, insulin only when delivered, and CGM only at its timestamp. The hidden event schedule and future controller actions must not enter forecasting features.
- Use one-minute integration if required for stability, then sample the noisy interstitial signal every five minutes. Preserve delivered basal/bolus and consumed/logged carbohydrate as separate concepts so carb-counting and adherence errors can be represented.
- Longitudinal acceptance should be run-level as well as person-level: reject numerical failures and impossible physiology, but avoid selecting only “well-controlled” years, which would erase real tails and treatment heterogeneity.

### Gaps

- Illness and psychological stress effects are weakly validated in the serious candidates.
- Menstrual-cycle, puberty progression, pregnancy, chronic complication and seasonal effects were not established in the located simulator literature.
- Realistic CGM dropout/compression-low/calibration/site-age processes and insulin-delivery occlusion histories need separate device-data evidence.

## Shortlist and fast falsification experiments

### Takeaway

The shortlist is: (A) py-mgipsim plus a new validated posterior cohort/slow-state layer, (B) Hovorka/Deichmann plus Cambridge hierarchical Bayesian sampling, (C) OHSU VPP ported or wrapped after license clarification, and (D) licensed UVA/Padova S2017 as a benchmark. ReplayBG/T1DSim_AI are an optional hybrid augmentation. Each should be killed quickly if it cannot produce stable, distinguishable, externally calibrated trajectories.

### Cited Findings

- py-mgipsim offers the closest ready Python integration with activity, meals, therapies and vectorized cohort execution — [Siket et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11926810/).
- Cambridge supplies both joint Bayesian e-cloning and measured 12-week day-to-day variability — [Haidar et al.](https://pubmed.ncbi.nlm.nih.gov/23864149/); [Ruan et al.](https://www.repository.cam.ac.uk/bitstreams/7cdc9336-46b0-4233-9103-1c9b6462eabe/download).
- OHSU supplies a published generate/screen/validate VPP with exercise and glucagon — [Resalat et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217301).
- UVA/Padova supplies the strongest regulatory and short-scenario benchmark, but only through licensed/requested MATLAB software for later versions — [developer review](https://pmc.ncbi.nlm.nih.gov/articles/PMC10658679/); [provider](https://tegvirginia.com/t1dms/).

### Inferences

- **A. py-mgipsim falsifier (two weeks):** generate 500 candidate subjects and 30 days each. Fail if fewer than 80% are numerically/physiologically acceptable without broad clipping, if accepted output has fewer than roughly 100 distinguishable phenotype clusters/nearest-neighbor profiles, or if event-conditioned CGM distributions remain visibly concentrated around the 20 seed subjects. Passing warrants a 90-day trial.
- **B. Hovorka/Deichmann + Bayesian population falsifier (three weeks):** fit a joint posterior to a real training cohort, hold out people and weeks, and posterior-predict meal/exercise response, TDI/ICR/ISF and day-to-day variation. Fail if 90% posterior predictive intervals systematically miss held-out distributions, exercise recovery is unstable, or parameter correlations collapse to boundaries.
- **C. OHSU VPP falsifier (one week after access):** reproduce the paper’s reported population generation and 3.5-day validation from clean checkout. Fail if results are not reproducible, code licensing cannot be resolved, or accepted-subject yield/diversity depends on undocumented manual tuning.
- **D. UVA/Padova S2017 falsifier (before purchase plus one week after):** request a written feature/license matrix and a trial or service run. Fail as corpus engine if automation/export rights, throughput or parameters are inaccessible; retain only as benchmark if 24-hour output distributions can be obtained.
- **E. Hybrid falsifier:** train on early windows and roll out 30 unseen days without teacher forcing. Fail if trajectories diverge, collapse to average profiles, leak future events, or a classifier can distinguish real versus synthetic windows with near-perfect accuracy after matching basic glucose metrics.
- **Cross-model proof-of-capability:** use identical held-out event scenarios and compare against real data at three levels: five-minute dynamics, day-level metrics, and person-level longitudinal covariance. Require ablations showing that added exercise, slow drift, meal model and sensor layer each improve held-out similarity rather than merely adding variance.
- **Forecasting utility gate:** pretrain identical past-only forecasting models on each synthetic corpus, fine-tune on equal real-data amounts, and compare against real-only pretraining across unseen people and calendar periods. Reject any simulator whose gains disappear under subject-held-out evaluation or whose errors worsen on hypoglycemia, post-meal and post-exercise strata.

### Gaps

- Numerical thresholds above are proposed engineering gates, not published clinical standards; calibrate them from the project’s real reference cohort before making go/no-go decisions.
- Licensing clarification is a prerequisite for OHSU code reuse and later UVA/Padova integration.
