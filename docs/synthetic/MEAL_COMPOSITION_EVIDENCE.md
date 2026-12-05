# Meal composition in type 1 diabetes: the evidence for the simulator

The simulator's gut model (Dalla Man) is driven by grams of carbohydrate alone. Each person has one meal-speed
multiplier (0.6 to 1.2), and every meal of that person has the same shape. Anton asked on 2026-12-05 whether
anyone had measured glucose curves on regular mixed food rather than on carbohydrate alone, since fat delays
the rise, protein adds late glucose, and people eat different diets. He also asked that every addition to the
simulator be justified for the paper. This file collects the evidence behind the meal-composition addition.

How it was gathered: a literature pass on 2026-12-05.
- **Read in full:** Wolpert 2013, Smart 2013, Paterson 2016, Normand 2001, Laxminarayan 2015, Faggionato 2026,
  MI-OMM 2024, Ryan 2008, O'Connell 2008, Basu 2009, the T1DEXI diet paper, the Swedish 2025 survey and the
  Srinivasan 2013 thesis.
- **Read as abstracts only:** Bell 2015, 2016 and 2020; Paterson 2017, 2019 and 2020; O'Connell 2021;
  Elleri 2013; Visentin 2016 and 2018; Fisher 2023; FinnDiane 2019.
- **Not read:** Dalla Man 2006 and 2007, Ahern 1993, Jones 2005, and Faggionato's IFAC 2025 paper.

Each number below is marked as measured, as fitted by others, or as an extrapolation.

## The simulator's meal model was already fitted on a meal with fat

Dalla Man, Rizza and Cobelli 2007 (IEEE TBME 54:1740, doi 10.1109/TBME.2007.893506) fitted the gut parameters
to triple-tracer meals in non-diabetic people. That database used the Mayo meal: 10 kcal/kg, 45 % carbohydrate,
40 % fat and 15 % protein, eaten within 15 minutes (measured; Basu et al. 2009, Diabetes Care,
https://pmc.ncbi.nlm.nih.gov/articles/PMC2671126). For a 70 kg adult that is about 79 g of carbohydrate, 31 g
of fat and 26 g of protein.

So kmax, kmin, kabs, b and d already describe a moderate-fat, moderate-protein meal. A composition term should
leave that reference meal unchanged, make a fat-free meal faster, and make a fatter meal slower.

## 1. Glucose after meals with equal carbohydrate and fixed insulin, in type 1 diabetes

- **Smart 2013**, Diabetes Care, https://pmc.ncbi.nlm.nih.gov/articles/PMC3836096 (33 children; measured).
  - Design: 30 g carbohydrate in four meals: 4 g fat with 5 g or 40 g protein, and 35 g fat with 5 g or 40 g
    protein. Insulin was dosed by the carbohydrate ratio.
  - Glucose peaked at 79, 96, 126 and 143 minutes, from the leanest meal to the richest.
  - At 300 minutes the meal high in both fat and protein was 5.4 mmol/L above the leanest one.
  - The fat and protein effects add up, with no interaction. Fat acts from 210 minutes and protein from 180.
    The fatty meals are lower at 60 minutes.
- **Wolpert 2013**, Diabetes Care, https://pmc.ncbi.nlm.nih.gov/articles/PMC3609492 (7 adults on closed loop;
  measured). A dinner of 96 g carbohydrate with 60 g fat needed 42 % more insulin than the same dinner with
  10 g fat (12.6 against 9.0 U; individual range −17 to +108 %). The extra insulin fell 5 to 10 hours after
  the meal.
- **Bell 2020**, Diabetes Care, https://doi.org/10.2337/dc19-0687 (pump users; measured, abstract only).
  - Design: 45 g carbohydrate with 0, 20, 40 or 60 g fat.
  - Fat lowers glucose over 0 to 2 hours, dose-dependently, and raises it over 2 to 5 hours. The type of fat
    made no difference.
  - Extra insulin needed: 6 % for 20 g fat, 6 % for 40 g and 21 % for 60 g.
- **Bell 2016**, Diabetes Care, https://doi.org/10.2337/dc15-2855 (abstract). A meal high in fat and protein
  needed 65 % more insulin (range 17 to 124 %).
- **O'Connell 2021**, Pediatric Diabetes, https://doi.org/10.1111/pedi.13273 (abstract). Fat alone, with no
  insulin, raised glucose by 0.28 mmol/L per 10 g of fat from 5.5 hours.
- **Paterson 2016**, Diabetic Medicine, https://pmc.ncbi.nlm.nih.gov/articles/PMC5064639 (measured, no insulin).
  - 12.5 g and 50 g of protein alone had no effect.
  - 75 g raised glucose by 0.71 mmol/L at 3 to 4 hours and by 1.65 at 4 to 5 hours; 100 g by 1.06 and 1.72.
  - The rise starts at about 90 to 100 minutes, is still rising at 5 hours, and is about as large as that of
    20 g of glucose.
- **Paterson 2017 and the 2019 systematic review** (https://doi.org/10.1111/dme.14119). With carbohydrate,
  protein raises glucose at 150 to 300 minutes from as little as 12.5 g; alone, from 75 g. Fat makes the effect
  larger.
- **Paterson 2020** (index page only). High-protein meals need about 30 % more insulin.
- **The pizza effect**, Jones 2005, read through the Srinivasan thesis. A meal of 90 g carbohydrate, 42 g fat
  and 45 g protein is best covered by an 8-hour dual-wave bolus; the bolus regimens diverge most at 8 to 12
  hours.
- **Glycaemic index.** At equal macronutrients, a low-GI meal was lower from 30 to 180 minutes, by up to
  4.2 mmol/L at 60 minutes (Ryan 2008, https://pmc.ncbi.nlm.nih.gov/articles/PMC2494635). A high-GI meal
  peaked at 76 minutes (O'Connell 2008, https://pmc.ncbi.nlm.nih.gov/articles/PMC2494638).
- **Bell 2015**, Diabetes Care 38:1008 (https://doi.org/10.2337/dc15-0100). In this review, seven of seven
  studies each found that fat, protein and GI change glucose after a meal.

## 2. How fast meal glucose appears in the blood

- **Normand 2001**, British Journal of Nutrition, https://doi.org/10.1079/BJN2001359 (measured; healthy women,
  isotope tracer).
  - With no fat or 15 g of fat, exogenous glucose appearance peaks first at 60 minutes.
  - With 40 g of fat the first peak is lost: appearance plateaus for about 3 hours and is still rising at
    7 hours.
  - Over 7 hours, 93 % of the glucose appeared with little fat and 80 % with 40 g.
- **Elleri 2013**, Diabetologia, https://doi.org/10.1007/s00125-013-2852-x (type 1; abstract).
  - The times to 25, 50 and 75 % appearance were 56, 100 and 153 minutes for a high-glycaemic-load meal, and
    88, 175 and 270 minutes for a low-load one.
  - By interpolation, about 41 % and 66 % appeared after 2 hours.
- **Faggionato 2026**, Journal of Diabetes Science and Technology,
  https://pmc.ncbi.nlm.nih.gov/articles/PMC13109242/ (fitted by others).
  - Data: 353 free-living meals of 110 closed-loop users.
  - Half-emptying of the stomach slows from 83 to 102 minutes with fat, and from 87 to 97 minutes with
    protein.
  - The share absorbed by 2 hours falls from 0.51 to 0.40 with fat, and from 0.51 to 0.42 with protein.
- **Laxminarayan 2015**, https://pmc.ncbi.nlm.nih.gov/articles/PMC4677112 (fitted by others to Wolpert's
  people). Peak meal-glucose appearance moves from 71 to 102 minutes with 60 g against 10 g of fat.
- **The simulator's own adults**, with a 50 g meal and their own parameters (a simulation of the Dalla Man gut
  model). The first appearance peak falls at 13 to 50 minutes, and 26 to 59 % appears after 2 hours (median
  about 44 %).

No triple-tracer study comparing high-fat with low-fat meals in type 1 diabetes was found.

## 3. Published extensions of the meal model

- **Faggionato, IFAC-PapersOnline 2025**, "Simulation of High-Fat High-Protein Meals Using the UVA/Padova T1D
  Simulator" (vol. 59(2), p. 103). This is the direct precedent. It was not read and is the first source to
  obtain.
  - Its companion paper (above) also reports insulin sensitivity falling after rich meals: from 8.5 to 6.5
    × 10⁻⁴ with fat and to 5.8 × 10⁻⁴ with protein.
  - Its thresholds are the dataset medians: 20 g fat and 21 g protein. Fat and protein correlate at 0.73.
- **MI-OMM 2024**, IEEE TBME, https://pmc.ncbi.nlm.nih.gov/articles/PMC10973685 (fitted by others). The Dalla
  Man gut model was fitted meal by meal in 47 people with type 1 diabetes. Medians, with interquartile ranges:
  - kabs: 0.0496 (0.0253 to 0.139)
  - kmax: 0.0295 (0.0235 to 0.0355)
  - kmin: 0.00807 (0.00622 to 0.0101)
  - b: 0.872
  - d: 0.283 per minute
- **Laxminarayan 2015** (fitted by others). 50 g more fat slows appearance by 1.44 times and lowers insulin
  sensitivity by 17 %.
- **Visentin 2016**, IEEE TBME (abstract). Breakfast is absorbed faster than lunch and dinner.
- **UVA/Padova S2017**, Visentin 2018. It has no meal-composition term.
- **Srinivasan 2013**, Lund thesis. Spreading ingestion over 175 to 300 minutes reproduces the late peaks of
  pizza and of high-fat pasta.

## 4. What people with type 1 diabetes eat

- **T1DEXI** (https://pmc.ncbi.nlm.nih.gov/articles/PMC11024491). Adults eat 164 to 171 g of carbohydrate a
  day, about 40 % of energy, over 4.7 to 5.0 eating occasions.
- **Sweden 2025** (https://pmc.ncbi.nlm.nih.gov/articles/PMC12666139). 183 g a day, 41 % of energy. 5.6 % follow
  a low-carbohydrate diet and 0.6 % an extreme one.
- **FinnDiane 2019** (https://www.pubmed.gov/31425769/). 7.6 % eat below 130 g a day or 26 % of energy.
- **Children, Fisher 2023** (https://doi.org/10.1155/2023/7102890). Dinner is the largest and richest meal:
  57 g carbohydrate, 33 g protein and 26 g fat. 55 % of dinners were high in both fat and protein.
- **Pump downloads, adults** (https://pmc.ncbi.nlm.nih.gov/articles/PMC5094321). 166 ± 71 g a day.

## What the simulator takes from this

Proposed, and to be checked against the realism gate and zero-shot use before it is kept (see the justification
ledger):

1. **Fat and protein slow gastric emptying.**
   - Each meal gets fat F and protein P. kmax and kmin are scaled by
     exp(−kF·(F − F_ref) − kP·(P − P_ref)).
   - F_ref and P_ref are the Mayo meal's 0.44 and 0.37 g/kg.
   - kF is about 0.01 per gram (the range 0.007 to 0.015 comes from Laxminarayan and Smart). kP is about
     0.003 to 0.006 per gram. Both values are extrapolations.
   - Check: a meal above 20 g of fat brings the share absorbed by 2 hours from about 0.51 down to about 0.40
     (Faggionato).
2. **Fat lowers insulin sensitivity late.** Insulin sensitivity is multiplied by (1 − 0.0035 per gram of fat)
   from about 2 to 10 hours after the meal (from Laxminarayan; Faggionato is of the same order). Check against
   the extra insulin of Wolpert and Bell 2020.
3. **Protein adds late glucose.** About 0.2 g of glucose per gram of protein (Khan 1992 by review; Paterson
   2016) arrives through a delayed kernel with onset at about 90 minutes and mode at 4 to 5 hours. It applies
   with carbohydrate from about 12.5 g of protein, and with protein alone only from about 75 g.
4. **A diet type per person.**
   - About 92 % standard (40 to 45 % of energy from carbohydrate), 6 to 8 % low-carbohydrate and about 0.5 to
     1 % very low.
   - Energy stays roughly constant, so less carbohydrate means more fat and protein.
   - Dinner is the richest meal. Fat and protein are drawn together with correlation 0.7.
5. **Meal-to-meal variation.** A per-meal log-normal term on the gut rates, with a spread of about ±20 % from
   MI-OMM, beside the existing per-person speed. Breakfast is faster.
