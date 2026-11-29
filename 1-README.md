# Cross-sectional analysis of self-reported stroke history in US adults (NHANES 2021-2023)

A cross-sectional analysis of NHANES 2021-2023 public data. The outcome is self-reported stroke history: "Has a doctor or other health professional ever told you that you had a stroke?" (CDC variable MCQ160F). The project describes how common this reported history is, which factors are associated with it, and how well a simple model classifies who reports it. It does not predict future stroke, does not evaluate screening, and is not a clinical tool. It is an educational analysis of public data.

## Data
- Source: CDC / National Center for Health Statistics, NHANES August 2021 to August 2023 public-use files: DEMO_L, MCQ_L, BPQ_L, DIQ_L, SMQ_L, SLQ_L, BMX_L. https://wwwn.cdc.gov/nchs/nhanes/
- Downloaded directly from the CDC by the script. No patient data from any hospital is used.
- Sample: adults aged 20+ with a stroke answer and a mobile exam center weight: 7,785 people, 367 with reported stroke history.
- Variables: age, sex, hypertension, high cholesterol, diabetes (prediabetes coded 0.5), ever smoked, usual sleep hours, BMI. All but age, sex and BMI are self-reported.

## What is weighted, and what is not
- Prevalence estimates and the odds ratios use the NHANES exam weight (WTMEC2YR).
- Uncertainty for the odds ratios uses cluster-robust standard errors grouped by strata and primary sampling unit (SDMVSTRA, SDMVPSU). This is an approximation of the survey design. It is NOT a full survey-design analysis (no Taylor-linearized variance, no subpopulation handling, no replicate weights). Confidence intervals for prevalence are not reported.
- The classification models (logistic regression, gradient boosting), AUC, Brier score, calibration and the net-benefit plot are UNWEIGHTED, done on the sample itself with repeated stratified cross-validation. They do not represent the US population.

## Methods
1. Weighted prevalence of reported stroke history, overall and by age band.
2. Weighted logistic regression for associations (odds ratios), cluster-robust SEs as above, on complete cases (5,856 people, 265 reported strokes).
3. Sensitivity analysis: multiple imputation (20 imputations, Rubin's rules), n = 7,785. Most missingness is BMI (23.5%).
4. Cross-sectional classification of reported stroke history, 5x5 repeated stratified cross-validation: AUC, Brier score, calibration, and a net-benefit curve.

## Results
- Weighted prevalence of reported stroke history: 3.56% overall. By age: 20-39 0.29%, 40-59 3.24%, 60-79 7.06%, 80+ 10.84%.
- Odds ratios (complete case): age 1.04 per year, hypertension 2.00, high cholesterol 1.70, diabetes/prediabetes 1.72, ever smoker 1.83, sleep hours 1.16 per hour. Male sex and BMI were not clearly associated. Imputed results were similar (`imputed_odds_ratios.csv`).
- Classification of reported stroke history: cross-validated AUC about 0.79 (logistic regression) and 0.78 (gradient boosting). Brier 0.0413 vs 0.0432 for a prevalence-only model.
- The net-benefit curve is shown only as a methods illustration. Because the outcome already happened, it says nothing about screening or future risk.

![calibration](calibration.png) ![net benefit](decision_curve.png)

## Limitations
- Cross-sectional design: exposures and outcome are measured together. These are associations, not causes, and the models cannot predict who will have a stroke. The sleep finding may be reverse causation.
- Self-reported outcome and mostly self-reported predictors: recall and reporting bias. People who died of stroke are not in the survey.
- No external validation, unweighted classification, approximate (not full design-based) uncertainty.
- Age 80+ is top-coded at 80 in NHANES.

## Reproduce
`pip install pandas statsmodels scikit-learn pyreadstat matplotlib`, then `python analysis.py` (downloads the CDC files) and `python extra.py`, or run `nhanes_stroke.ipynb`.

## Credit
NHANES data: U.S. Centers for Disease Control and Prevention, National Center for Health Statistics. Analysis by Anas Mansour.
