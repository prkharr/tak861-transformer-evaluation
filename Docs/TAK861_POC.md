# TAK861 deep learning and AutoML proof of concept

Can we automate how we turn 12 months of claims into model inputs and improve patient ranking? The study predicted a first qualifying advanced therapy fill in the next 90 days. The best observed ranking depended on whether the team reviewed records or individual patients.

## What the final TEST showed

**For 6,589 records, the weighted blend found 341 positives.** Static LightGBM found 303. That is **38 more positive records (+12.5%)** at the same list size. The positive rate rose from 4.60% to 5.18%.

**The gain remains uncertain.** Lift at 10% rose from 2.570 to 2.892. The difference was +0.322, with a 95% interval from −0.009 to +0.591. The interval includes zero.

**For 382 patients, original NLP fusion found 153 positives.** Monthly counts found 151, the blend 143 and static LightGBM 127. This exploratory comparison used only each patient’s latest eligible record.

## Study design

A snapshot represents one patient on one scoring date. It is positive if the first qualifying fill appears in claims 1 to 90 days later. Several snapshots can precede the same fill.

From February 2022 to January 2026, 25,925 patients contributed 449,199 snapshots. Each patient stayed in one split.

| Split | Patients | Snapshots | Positive snapshots |
|---|---:|---:|---:|
| Training | 18,193 | 315,343 | 5,166 |
| Validation | 3,919 | 67,969 | 1,141 |
| TEST | 3,813 | 65,887 | 1,179 |

**Lift at 10%** compares the positive rate in the top tenth of the ranking with the overall rate. The blend captured 28.9% of all TEST positives (341 of 1,179) in that tenth. Its 5.18% positive rate was 2.892 times the overall rate of 1.79%, using unrounded counts.

## How the models compared

The first four numeric columns show lift at each cutoff. At 10%, each model selected 6,797 validation records and 6,589 TEST records. The last two columns count positive TEST records in that top 10% and the distinct patients with those records.

| Model | Validation 10% | TEST 10% | TEST 20% | TEST 30% | Positive records | Distinct patients |
|---|---:|---:|---:|---:|---:|---:|
| Weighted blend | 3.006 | 2.892 | 2.260 | 1.903 | 341 | 177 |
| Retuned NLP fusion | 2.883 | 2.824 | 2.180 | 1.792 | 333 | 167 |
| Time-aware LightGBM | 2.883 | 2.773 | 2.256 | 1.891 | 327 | 173 |
| Monthly counts | 2.734 | 2.756 | 1.963 | 1.668 | 325 | 167 |
| Static fusion | 2.787 | 2.731 | 2.061 | 1.778 | 322 | 165 |
| Original NLP fusion | 2.954 | 2.706 | 2.184 | 1.826 | 319 | 156 |
| Retuned static LightGBM | 2.445 | 2.629 | 2.146 | 1.804 | 310 | 150 |
| Static LightGBM baseline | 2.533 | 2.570 | 2.159 | 1.860 | 303 | 150 |

On validation, the blend captured 343 positives (+18.7%) and original NLP fusion captured 337 (+16.6%) against 289 for static LightGBM. Retuning lowered validation lift at 10% for both NLP fusion and static LightGBM, but raised it on TEST.

On TEST, the blend found 14 more positives than time-aware LightGBM at 10%. The lift difference was +0.119 (95% interval −0.026 to +0.257). The gap narrowed to one record at 20% (533 versus 532) and four at 30% (673 versus 669).

### Why the patient ranking changed

The blend’s 6,589 records covered 1,439 people, compared with 1,126 for static LightGBM. To equalize the number of people reviewed, we kept each patient’s latest eligible record **before ranking**. This changed the overall positive rate to 12.0% (457 of 3,813). Lift in this table uses that higher rate.

| Model | Positives among 382 people | Lift at 10% |
|---|---:|---:|
| Original NLP fusion | 153 | 3.342 |
| Monthly counts | 151 | 3.298 |
| Retuned NLP fusion | 150 | 3.276 |
| Static fusion | 145 | 3.167 |
| Weighted blend | 143 | 3.123 |
| Time-aware LightGBM | 136 | 2.970 |
| Retuned static LightGBM | 129 | 2.818 |
| Static LightGBM baseline | 127 | 2.774 |

## How the models used claims

Consider a patient with two sleep studies in June, one in May and none in the previous ten months. Sleep–wake diagnoses appear in May and February.

| Approach | What the model sees at the end of June |
|---|---|
| Static LightGBM | Annual summaries, including three studies and the number of distinct providers. |
| Monthly counts | A Transformer reads counts across 12 months. The newest three are 2, 1 and 0. |
| Static fusion | The Transformer’s monthly representation plus the current AutoML summary. |
| NLP fusion | Natural language processing (NLP) adds diagnosis and procedure code descriptions to monthly counts. Two occurrences of “sleep study” receive a frequency weight of 1 + ln(2) = 1.69 before weighting by rarity and normalizing. No clinical notes enter the model. |
| Time-aware LightGBM | Recency, active months, change in monthly average and trend for each event type. A ninth indicator requires a study in the past six months and a diagnosis in the past three, including June. |

With the same LightGBM training budget, adding timing features raised validation lift at 10% from 2.060 to 2.445 (235 to 279 positives). The final models used different training settings, so timing alone cannot explain their full difference.

In a smaller single-seed pilot, local masked-code pretraining yielded lower lift than training from scratch (1.367 versus 1.735). The pilot did not evaluate external Med-BERT weights.

## How we tested the blend

We tuned the models across three training folds split by patient. We repeated supervised feature selection within each training partition. The text vocabulary used unlabeled documents across all training folds. The original models used validation for early stopping. The retuned models chose training lengths within the training set.

We tested blend weights in 5% steps using predictions for training patients who were left out of each fit. The final blend combined **80% time-aware LightGBM and 20% retuned NLP fusion** after averaging each model’s scores across three seeds. All 21 checkpoints and eight model outputs reproduced saved validation scores within 0.00002 before TEST scoring.

The primary comparison was the blend versus static LightGBM at 10% of TEST records. The 95% intervals used 2,000 paired resamples of whole patients with predictions held fixed. They exclude retraining and model selection uncertainty. Final tuning excluded TEST labels, though earlier evaluations included some TEST patients. Claims coverage and eligibility rules also limit these retrospective findings.

## What to test next

**Use scores for ranking.** The blend led on TEST ROC AUC (0.6979) and average precision (0.0488). Its mean score was 14.40% against a 1.79% observed rate. Probability estimates need calibration and independent validation.

**Choose the review unit before testing a later cohort.** For recurring record review, compare the blend with time-aware LightGBM, which fits the existing tabular workflow. For a fixed patient list, compare original NLP fusion with monthly counts. Measure preparation time alongside ranking quality. The study did not measure time savings or clinical impact.
