# OBSYN: Obesity Levels, 77 % Synthetic Rows and What a Model Is Worth on Real People

**Dataset:** UCI 544, *Estimation of obesity levels based on eating habits and physical condition* (2,111 rows, Mexico, Peru and Colombia, CC BY 4.0).
**Question:** this dataset is widely used to show 95 %+ accuracy. The authors state that only 23 % of the rows are survey answers; the rest were generated with SMOTE to balance the classes. What does a model learn about real people?

![Validation schemes](images/obsyn_validation_schemes.png)

## Key numbers

| | Value |
|---|---|
| Rows identified as real survey answers | **515 of 2,111 (24.4 %)** |
| Real rows in the "Obesity III" class | **3** (321 synthetic) |
| Labels that match the BMI class (real rows) | 96.9 % |
| Habits only, LightGBM, random 5-fold on all rows | 85.3 % accuracy |
| Habits only, LightGBM, trained and tested on real rows | **52.4 %** |
| Always predicting "Normal weight" on real rows | **55.7 %** |
| Real vs synthetic detector, after rounding every value | AUC 0.955 |

## Findings

**1. The real rows can be found.** The questionnaire only offered whole answers (vegetable frequency 1 to 3, meals 1 to 4, and so on) and ages are whole years. SMOTE interpolates between neighbours and produces fractional values. Rows whose answers and age are all whole numbers: 515, or 24.4 % (the authors report 23 %). The 24 duplicate rows are all among them.

**2. The balanced classes are synthetic.** Real people are 56 % normal weight; "Obesity III" has 3 real respondents and 321 generated rows. A model scored on the balanced file is scored mostly on interpolations of a handful of people.

**3. With height and weight, the task is arithmetic.** The label follows the BMI class for 96.9 % of real rows: a model given height and weight is mostly recomputing BMI. The 97 % accuracy says nothing about eating habits.

**4. With habits only, nothing beats the majority class on real people.**

| Habits only, accuracy | Logistic | LightGBM |
|---|---|---|
| Random 5-fold, all rows (as usually published) | 61.9 % | 85.3 % |
| Same predictions, scored on real rows | 35.3 % | 57.7 % |
| Real rows held out, synthetic rows in training | 33.8 % | 59.6 % |
| Real rows only, 5-fold | 55.3 % | 52.4 % |
| Always "Normal weight" | 55.7 % | 55.7 % |

The 85 % comes from scoring interpolated rows that sit between training rows. On real respondents the best figure is 59.6 %, and it needs synthetic rows in training that were generated from neighbours of the test respondents themselves, so even that small gain is not clean.

**5. Synthetic rows differ beyond their decimals.** Once every answer, age, height and weight is rounded (so the fractional clue is gone), a classifier still separates real from synthetic rows with AUC 0.955. The generated population is not the surveyed one.

| Classes | Real-row confusion (habits only) |
|---|---|
| ![Class mix](images/obsyn_class_mix.png) | ![Confusion](images/obsyn_real_confusion.png) |

## Method

- **Real flag:** all of `FCVC`, `NCP`, `CH2O`, `FAF`, `TUE` and `Age` are whole numbers.
- **BMI audit:** BMI classes with the authors' thresholds (18.5, 25, 30, 35, 40); the Overweight I/II split is taken at 27.5, which the paper does not state.
- **Feature sets:** all predictors, or habits only (height and weight removed).
- **Models:** standardised logistic regression and LightGBM (300 trees, 15 leaves).
- **Schemes:** stratified 5-fold everywhere; the "real held out" scheme adds every synthetic row to each training fold.
- **Detector:** LightGBM on rounded values, 5-fold AUC.

## Run

```powershell
.\run.ps1                       # pipeline: artifacts/results.json and images/
python -m pytest -q             # 10 tests, including ELMAS compliance
```

Notebook: [`notebooks/obsyn_synthetic_rows_study.ipynb`](notebooks/obsyn_synthetic_rows_study.ipynb).

## Limits

- The real flag is a rule, not a published column; a few real rows with an unusual whole-number pattern could be misclassified, and the share found (24.4 %) is close to but not exactly the 23 % reported.
- 515 real rows with tiny minority classes: macro F1 on real rows is noisy and is reported in `artifacts/results.json` rather than in the headline.
- Nothing here says eating habits are unrelated to obesity; it says this file cannot show it.

## Structure

```
src/core            configuration and contracts
src/ingestion       loading, real-answer flag, BMI audit
src/modeling        design matrices, classifiers, detector
src/evaluation      validation schemes and detector AUC
src/visualization   figures
```

Source: F. M. Palechor and A. de la Hoz Manotas, *Dataset for estimation of obesity levels based on eating habits and physical condition in individuals from Colombia, Peru and Mexico*, Data in Brief, 2019.
