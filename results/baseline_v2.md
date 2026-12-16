# Baseline evaluation v2

Both evaluations use the problem assignments from `data/splits_frozen.json` (seed 0); the CSV split column is ignored. Logistic regression uses `class_weight=balanced`. C is selected from `0.01, 0.1, 1, 10, 100` by validation macro-F1. All bootstrap intervals use 1,000 row resamples with seed 0.

Frozen problem counts: train 41, val 20, test 16. Synthetic rows: train 3083, val 661, test 661.

Synthetic test classes reported (support >= 7): array_indexing, integer_overflow, missing_reset, off_by_one, wrong_operator, wrong_variable.
Real test: 47 rows retained for the four requested labels; excluded 38 `other` rows and 5 rows from other/low-support classes (total 43 of 90).

## Main results

Macro-F1 includes only the reportable classes in each evaluation set. CIs are percentile 95% bootstrap intervals.

| Baseline | Evaluation | C | Model macro-F1 (95% CI) | Majority macro-F1 | Shuffled-label macro-F1 |
|---|---|---:|---:|---:|---:|
| whole-program TF-IDF + logistic regression | Synthetic test | 100 | 0.398 [0.343, 0.452] | 0.049 | 0.153 |
| whole-program TF-IDF + logistic regression | Real test | 100 | 0.132 [0.052, 0.214] | 0.065 | 0.134 |
| changed-line-only (identifiers abstracted) | Synthetic test | 100 | 0.789 [0.740, 0.822] | 0.049 | 0.148 |
| changed-line-only (identifiers abstracted) | Real test | 100 | 0.304 [0.175, 0.429] | 0.065 | 0.201 |

## whole-program TF-IDF + logistic regression: per-class metrics

### Synthetic test

Macro-F1: **0.398** (95% CI [0.343, 0.452]); n=661.

| Class | Precision (95% CI) | Recall (95% CI) | F1 (95% CI) |
|---|---:|---:|---:|
| array_indexing | 0.705 [0.625, 0.780] | 0.541 [0.465, 0.617] | 0.612 [0.545, 0.675] |
| integer_overflow | 0.333 [0.000, 0.750] | 0.167 [0.000, 0.400] | 0.222 [0.000, 0.471] |
| missing_reset | 0.082 [0.018, 0.167] | 0.500 [0.142, 0.858] | 0.140 [0.033, 0.267] |
| off_by_one | 0.561 [0.500, 0.624] | 0.683 [0.614, 0.747] | 0.616 [0.561, 0.668] |
| wrong_operator | 0.462 [0.385, 0.545] | 0.449 [0.371, 0.533] | 0.455 [0.384, 0.524] |
| wrong_variable | 0.423 [0.316, 0.538] | 0.289 [0.205, 0.370] | 0.344 [0.254, 0.422] |

### Real test

Macro-F1: **0.132** (95% CI [0.052, 0.214]); n=47.

| Class | Precision (95% CI) | Recall (95% CI) | F1 (95% CI) |
|---|---:|---:|---:|
| array_indexing | 0.091 [0.000, 0.300] | 0.056 [0.000, 0.188] | 0.069 [0.000, 0.222] |
| off_by_one | 0.333 [0.100, 0.572] | 0.333 [0.111, 0.589] | 0.333 [0.100, 0.524] |
| wrong_variable | 0.111 [0.000, 0.333] | 0.143 [0.000, 0.500] | 0.125 [0.000, 0.353] |
| integer_overflow | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |


## changed-line-only (identifiers abstracted): per-class metrics

### Synthetic test

Macro-F1: **0.789** (95% CI [0.740, 0.822]); n=661.

| Class | Precision (95% CI) | Recall (95% CI) | F1 (95% CI) |
|---|---:|---:|---:|
| array_indexing | 0.836 [0.774, 0.891] | 0.738 [0.669, 0.807] | 0.784 [0.728, 0.831] |
| integer_overflow | 0.857 [0.625, 1.000] | 1.000 [1.000, 1.000] | 0.923 [0.769, 1.000] |
| missing_reset | 0.889 [0.600, 1.000] | 1.000 [1.000, 1.000] | 0.941 [0.750, 1.000] |
| off_by_one | 0.757 [0.698, 0.808] | 0.885 [0.841, 0.926] | 0.816 [0.774, 0.852] |
| wrong_operator | 0.657 [0.574, 0.735] | 0.612 [0.532, 0.689] | 0.634 [0.558, 0.694] |
| wrong_variable | 0.660 [0.568, 0.752] | 0.614 [0.526, 0.699] | 0.636 [0.558, 0.708] |

### Real test

Macro-F1: **0.304** (95% CI [0.175, 0.429]); n=47.

| Class | Precision (95% CI) | Recall (95% CI) | F1 (95% CI) |
|---|---:|---:|---:|
| array_indexing | 0.667 [0.375, 0.917] | 0.444 [0.214, 0.650] | 0.533 [0.286, 0.718] |
| off_by_one | 0.364 [0.100, 0.667] | 0.267 [0.067, 0.501] | 0.308 [0.083, 0.541] |
| wrong_variable | 0.167 [0.000, 0.571] | 0.143 [0.000, 0.500] | 0.154 [0.000, 0.429] |
| integer_overflow | 0.182 [0.000, 0.444] | 0.286 [0.000, 0.667] | 0.222 [0.000, 0.480] |

## Learning curve

Training subsets are nested deterministic samples of whole train-split problems (seed 0); C is re-selected on the unchanged validation problems at each size.

| Baseline | Train problems | Train rows | Selected C | Synthetic test macro-F1 | Real test macro-F1 |
|---|---:|---:|---:|---:|---:|
| whole-program TF-IDF + logistic regression | 11 (25%) | 763 | 100 | 0.256 | 0.129 |
| whole-program TF-IDF + logistic regression | 21 (50%) | 1495 | 100 | 0.381 | 0.136 |
| whole-program TF-IDF + logistic regression | 41 (100%) | 3083 | 100 | 0.398 | 0.132 |
| changed-line-only (identifiers abstracted) | 11 (25%) | 763 | 0.1 | 0.574 | 0.278 |
| changed-line-only (identifiers abstracted) | 21 (50%) | 1495 | 10 | 0.756 | 0.264 |
| changed-line-only (identifiers abstracted) | 41 (100%) | 3083 | 100 | 0.789 | 0.304 |

