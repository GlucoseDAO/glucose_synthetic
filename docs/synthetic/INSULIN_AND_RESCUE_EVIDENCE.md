# Insulin types and rescue carbohydrates: the evidence for the simulator

The simulator gives every person one subcutaneous insulin, the UVA/Padova 2008 model with each template's own
kd, ka1 and ka2. Pump users, injectors and the closed loop all share it. Rescue carbohydrates go through the
same gut model as a mixed meal. Anton asked on 2026-12-05 for an insulin type per person and fast carbohydrates
for lows, with the curves checked against the literature first. He also asked that every addition be justified
for the paper.

This file is the evidence from a literature pass on 2026-12-05. Tags:
- **M**: measured in a clamp, a trial or a label.
- **F**: fitted by another group.
- **E**: our own fit, from the scripts in `scripts/evidence/`. These are not peer-reviewed.

## What matters most

- **The template insulin has no absorption delay.** With the adult template, plasma insulin starts rising at
  time 0 and reaches half its peak at about 11 minutes. Lispro and aspart take 25 to 29 minutes (M). Its peak
  timing does match the standard analogues: appearance peaks at 43 minutes and plasma at about 54 minutes.
  - The Padova group's own later models add a delay τ: 7.6 minutes (Schiavon 2018) and 5.6 minutes
    (Faggionato 2021).
  - Without a delay, faster insulins cannot be made by scaling rates. Such fits missed by 30 to 50 % (E).
- **No usable published UVA/Padova parameters exist for Fiasp or ultra-rapid lispro.**
  - Fiasp was fitted by Diaz, Colmegna and Breton (2023), but the values are only in a supplement we could not
    obtain.
  - Ultra-rapid lispro was fitted only after changing the model to saturable diffusion. A linear model cannot
    match both its peak and its tail (Colmegna 2022).
- **The Dalla Man gut model's shape does not depend on the dose.** Its emptying thresholds scale with the meal,
  so 15 g of glucose takes the same course as 75 g: half absorbed at about 72 minutes. Real glucose leaves the
  stomach at a roughly constant rate of about 0.57 g/min (Brener 1983, M), so a small rescue dose empties much
  faster.

## 1. Pharmacokinetics and pharmacodynamics, all measured

### Injection, adults with type 1 diabetes

**Lispro (Humalog)** [1, 2, 3]
- Onset of appearance: 6.8 minutes.
- Half of peak plasma insulin: 29.0 minutes.
- Time to peak plasma insulin: 30 to 90 minutes (label); 73, 79 and 95 minutes at 8, 30 and 90 U.
- Peak effect at 112, 149 and 192 minutes, at 8, 30 and 90 U.
- The effect ends at 301, 435 and 589 minutes, at the same doses.

**Aspart (NovoRapid)** [4, 5, 6]
- Onset of appearance: about 9 minutes.
- Half of peak plasma insulin: 26.7 minutes.
- Time to peak plasma insulin: 40 to 50 minutes (label).
- Peak effect at 1 to 3 hours; duration 3 to 5 hours.

**Faster aspart (Fiasp)** [5, 6, 7, 8]
- Onset of appearance: about 4 minutes, 4.9 minutes earlier than aspart.
- Half of peak plasma insulin: 18.7 minutes, 0.70 times aspart's.
- Time to peak plasma insulin: 0.89 times aspart's; about 63 minutes at 0.2 U/kg.
- Exposure over the first 30 minutes is 2.0 times aspart's, and from 2 hours on 0.89 times.
- Peak effect at about 91, 122 and 133 minutes at 0.1, 0.2 and 0.4 U/kg. Glucose returns to baseline after
  5, 6 and 7 hours.

**Ultra-rapid lispro (Lyumjev)** [1, 5, 9, 10]
- Onset of appearance: 1.3 minutes, against lispro's 6.8.
- Half of peak plasma insulin: 12.8 to 14.8 minutes.
- Time to peak plasma insulin: about 57 minutes.
- Exposure is 3.0 times lispro's over the first 30 minutes, and 0.57 times from 3 hours on.
- Peak effect at 120, 138 and 174 minutes at 7, 15 and 30 U. Glucose returns to baseline after 4.6, 6.2 and
  7.3 hours.

**Regular human insulin (Humulin R)** [11]
- The effect begins after about 30 minutes.
- Time to peak plasma insulin: about 2 hours.
- Peak effect at about 3 hours; the effect ends after about 8 hours.

**Inhaled insulin (Afrezza)** [3]
- Time to peak plasma insulin: 15 to 19 minutes.
- Peak effect at 33 to 55 minutes; the effect ends after 109 to 385 minutes, depending on the dose.

**So ultra-rapid insulin does not "act for 2 hours".** It starts faster and does more of its work early, but
its glucose effect still lasts 4.6 to 7.3 hours, depending on the dose.

### Pump infusion

- **Fiasp against aspart, bolus by pump** [12]:
  - half of peak plasma insulin at 20.7 against 32.5 minutes;
  - time to peak plasma insulin 56.6 against 82.3 minutes;
  - exposure over the first 30 minutes 2.95 times aspart's;
  - peak effect at 111.9 against 130.6 minutes.

  Fiasp's advantage is larger by pump than by injection.
- **Ultra-rapid lispro against lispro** [13]. Its advantage is smaller by pump: half of peak plasma insulin
  6 minutes earlier, against 12 minutes earlier by injection.

## 2. Published model fits

| Insulin | Values | Tag | Source |
|---|---|---|---|
| Fast analogue, 116 people | τ 7.6 min, kd 0.028, ka2 0.014 per min; ka1 is about 0 except in slow absorbers | F | Schiavon, Dalla Man, Cobelli 2018 [14] |
| Lispro, population model | τ 5.62 min, kd 0.0283, ka1 0.000134, ka2 0.0128 per min, ke 0.113 per min | F | Faggionato, Schiavon, Dalla Man 2021 [15] |
| Fiasp | fitted to 8-hour clamps; values in an unobtained supplement; aspart, Fiasp and AT247 as speed factors 1, 1.15 and 1.4 | F | Diaz, Colmegna, Breton 2023 [16] |
| Ultra-rapid lispro | saturable-diffusion model; against lispro, ka1 ×13, kd ×1.45, τ ×0.5 | F | Colmegna 2022 [17] |
| Scaled analogues | kd and ka2 scaled by a factor α; about 1.6 for a faster lispro | F | Colmegna 2020 [18] |

## 3. Fast carbohydrates

- **Gut model fitted to a 75 g glucose drink** (Dalla Man, Camilleri, Cobelli 2006 [19], F). kmax 0.045, kmin
  0.013, kabs 0.205 per minute, b 0.85, c 0.25. For a mixed meal the same paper gives kmax 0.054, kmin 0.006 and
  kabs 0.071.
- **Measured responses:**
  - Glucose empties from the stomach at 0.57 g/min, whatever its concentration [20].
  - Hypoglycaemia speeds emptying about 1.75 times [21].
  - 10 and 20 g of glucose taken in a low peaked at 30 and 45 minutes [22].
  - Tablets and solutions raise glucose within 10 minutes; gel and juice are slower [23].
- **No gut parameters fitted to glucose tablets or gel were found.**

| Gut setting, our simulation (E) | Appearance peak (min) | Half absorbed (min) | 90 % absorbed (min) | Absorbed by 30 / 60 min |
|---|---|---|---|---|
| Mixed-meal parameters | 23 | 71 | 205 | 23 % / 45 % |
| Glucose-drink parameters, thresholds scaled to the dose (as published) | 16 | 72 | 140 | 22 % / 42 % |
| Glucose-drink parameters, thresholds fixed in grams (15 to 20 g empties at kmax) | 28 | 42 | 92 | 31 % / 71 % |
| Constant emptying at 0.57 g/min, 15 g | 26 | 18 | 29 | 91 % by 30 min |

The truth for tablets probably lies between the last two rows. Both fit the measured peaks of 30 to 45 minutes.

## 4. Who uses which insulin

- **English community dispensing, July 2026** (a public analysis of the NHS dataset [26], not peer-reviewed):
  - Fiasp 14.4 %, Lyumjev 3.9 %, NovoRapid 61.0 %, Humalog 11.4 %, Trurapi 7.5 %.
  - Ultra-rapid insulin rose from 6.1 % in 2020 to 17.6 %, and is 19.4 % in vials and pump cartridges.
- **No registry share of ultra-rapid insulin among pump or closed-loop users was found.**

## What the simulator takes from this

Proposed, and to be checked against the realism gate and zero-shot use before it is kept:

1. **A delay τ before the first insulin compartment, and four types.** Our fit is to a mean subject (E). Each
   person's own kd and ka2 are multiplied by the ratio to the standard row, and ka1 and τ are set by type.

   | Type | kd | ka1 | ka2 | τ (min) | Onset / half of peak / peak plasma / half absorbed / 90 % absorbed (min) |
   |---|---|---|---|---|---|
   | Standard (lispro, aspart) | 0.0217 | about 0 | 0.0193 | 4.5 | 7 / 24.5 / 64 / 87 / 195 |
   | Fiasp | 0.0133 | 0.0026 | 0.0311 | 3.6 | 4.2 / 17 / 53 / 76 / 186 |
   | Ultra-rapid lispro | 0.0772 | 0.0009 | 0.0156 | 0 | 1.3 / 12.3 / 37 / 58 / 161 |
   | Regular human | 0.0145 | about 0 | 0.0147 | 9.4 | 12 / 34 / 87 / 123 / 274 |

   - The standard row is close to Faggionato's fit (kd 0.0283, ka2 0.0128, τ 5.6).
   - The ultra-rapid row's tail is still too slow, as Colmegna found for any linear model.
   - Regular insulin's peak is too early.
2. **Who gets which type.** About 18 to 20 % of pump and loop users get an ultra-rapid insulin, split between
   Fiasp and Lyumjev as dispensed. Everyone else gets the standard analogue. In a pump, Fiasp's early speed-up
   is larger and Lyumjev's about half.
3. **Rescue carbohydrates.** They get their own gut path, with the glucose-drink parameters and emptying
   thresholds fixed in grams: half absorbed at about 42 minutes, against 71 minutes for a meal.

## Sources

1. Linnebjerg et al. 2020, Clin Pharmacokinet 59:1589, https://pmc.ncbi.nlm.nih.gov/articles/PMC7716921/
2. Humalog US label, https://uspl.lilly.com/humalog/humalog.html
3. Grant, Heise, Baughman 2022, Clin Pharmacokinet, https://pmc.ncbi.nlm.nih.gov/articles/PMC8891188/
4. NovoLog US label, https://www.novo-pi.com/novolog.pdf
5. Heise, Linnebjerg et al. 2020, Diabetes Obes Metab, https://pmc.ncbi.nlm.nih.gov/articles/PMC7540588/
6. Heise et al. 2017, Clin Pharmacokinet, https://doi.org/10.1007/s40262-017-0514-8
7. Fiasp US label, https://www.novo-pi.com/fiasp.pdf
8. Fiasp SmPC, https://www.medicines.org.uk/emc/product/8109/smpc
9. Leohr et al. 2021, Clin Pharmacokinet 60:1423, https://pmc.ncbi.nlm.nih.gov/articles/PMC8585827/
10. Lyumjev US label, https://uspl.lilly.com/lyumjev/lyumjev.html
11. Humulin R US label, https://pi.lilly.com/us/humulin-r-pi.pdf
12. Heise, Zijlstra et al. 2017, Diabetes Obes Metab 19:208, https://pmc.ncbi.nlm.nih.gov/articles/PMC5299522/
13. Leohr et al. 2024, Diabetes Obes Metab, https://doi.org/10.1111/dom.15307
14. Schiavon, Dalla Man, Cobelli 2018, IEEE Trans Biomed Eng 65:2079
15. Faggionato, Schiavon, Dalla Man 2021, Metabolites 11:235, https://doi.org/10.3390/metabo11040235
16. Diaz, Colmegna, Breton 2023, Diabetes Technol Ther, https://pmc.ncbi.nlm.nih.gov/articles/PMC10066764/
17. Colmegna et al. 2022, J Diabetes Sci Technol 18:676, https://pmc.ncbi.nlm.nih.gov/articles/PMC11089876/
18. Colmegna et al. 2020, J Diabetes Sci Technol 15:833, https://pmc.ncbi.nlm.nih.gov/articles/PMC8258534/
19. Dalla Man, Camilleri, Cobelli 2006, IEEE Trans Biomed Eng 53:2472
20. Brener et al. 1983, Gastroenterology, https://doi.org/10.1016/s0016-5085(83)80232-7
21. Schvarcz et al. 1993, Diabet Med, https://doi.org/10.1111/j.1464-5491.1993.tb00141.x
22. Wiethop and Cryer 1993, Diabetes Care 16:1131, https://doi.org/10.2337/diacare.16.8.1131
23. Slama et al. 1990, Arch Intern Med, https://doi.org/10.1001/archinte.1990.00390150083016
24. Brodows et al. 1984, JAMA, https://doi.org/10.1001/jama.1984.03350240024032
25. Taleb et al. 2023, Front Endocrinol, https://pmc.ncbi.nlm.nih.gov/articles/PMC10272543/
26. UK dispensing analysis, https://github.com/tim2000s/rapid-insulin-prescribing
