# Oracle-Line Baseline v1

> **How to read this:** real rows are Runtime Error bugs only, `other` is excluded, and oracle-line means localization is given, not predicted.

Synthetic training uses the `train` split only. L0 contains changed lines; L2 adds two neighboring lines on either side.

Models use `random_state=0`; macro-F1 intervals use 1,000 bootstrap resamples with seed 0.

Training rows: **128**; trained classes: **3** (array_indexing, off_by_one, wrong_operator).

| Training class | Rows |
| --- | ---: |
| array_indexing | 35 |
| off_by_one | 73 |
| wrong_operator | 20 |

Classes with fewer than 5 training rows: none

Real-test rows used: **33/90** (reportable labels also observed in synthetic training).

| Dropped real-test label | Rows |
| --- | ---: |
| integer_overflow | 7 |
| missing_reset | 3 |
| other | 38 |
| wrong_operator | 2 |
| wrong_variable | 7 |

## Majority-class baseline

##### Validation

Rows: **7**; classes present: **2** (off_by_one, wrong_operator).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.417 | [0.300, 0.500] | 0.714 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| off_by_one | 0.714 | 1.000 | 0.833 |
| wrong_operator | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### In-distribution test

Rows: **7**; classes present: **3** (off_by_one, wrong_operator, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.242 | [0.148, 0.308] | 0.571 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| off_by_one | 0.571 | 1.000 | 0.727 |
| wrong_operator | 0.000 | 0.000 | 0.000 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 4 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### Real test

Rows: **33**; classes present: **2** (array_indexing, off_by_one).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.312 | [0.233, 0.389] | 0.455 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.000 | 0.000 | 0.000 |
| off_by_one | 0.455 | 1.000 | 0.625 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 18 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 15 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### L0

##### Validation

Rows: **7**; classes present: **2** (off_by_one, wrong_operator).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 1.000 | [0.500, 1.000] | 1.000 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| off_by_one | 1.000 | 1.000 | 1.000 |
| wrong_operator | 1.000 | 1.000 | 1.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### In-distribution test

Rows: **7**; classes present: **3** (off_by_one, wrong_operator, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.489 | [0.200, 0.667] | 0.714 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| off_by_one | 0.667 | 1.000 | 0.800 |
| wrong_operator | 1.000 | 0.500 | 0.667 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 4 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### Real test

Rows: **33**; classes present: **2** (array_indexing, off_by_one).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.720 | [0.557, 0.865] | 0.667 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.857 | 0.667 | 0.750 |
| off_by_one | 0.714 | 0.667 | 0.690 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 12 | 4 | 2 | 0 | 0 | 0 | 0 |
| off_by_one | 2 | 10 | 3 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### L2

##### Validation

Rows: **7**; classes present: **2** (off_by_one, wrong_operator).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 1.000 | [0.500, 1.000] | 1.000 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| off_by_one | 1.000 | 1.000 | 1.000 |
| wrong_operator | 1.000 | 1.000 | 1.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### In-distribution test

Rows: **7**; classes present: **3** (off_by_one, wrong_operator, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.667 | [0.333, 0.667] | 0.857 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| off_by_one | 1.000 | 1.000 | 1.000 |
| wrong_operator | 1.000 | 1.000 | 1.000 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 4 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### Real test

Rows: **33**; classes present: **2** (array_indexing, off_by_one).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.525 | [0.361, 0.681] | 0.455 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.600 | 0.333 | 0.429 |
| off_by_one | 0.643 | 0.600 | 0.621 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 6 | 5 | 7 | 0 | 0 | 0 | 0 |
| off_by_one | 4 | 9 | 2 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Shuffled-label sanity check

Training labels were permuted with seed 0. A warning is raised when shuffled-label macro-F1 exceeds majority by more than 0.10.

| Feature | Evaluation set | Shuffled macro-F1 | Accuracy | Majority macro-F1 |
| --- | --- | ---: | ---: | ---: |
| L0 | Validation | 0.222 | 0.286 | 0.417 |
| L0 | In-distribution test | 0.133 | 0.143 | 0.242 |
| L0 | Real test | 0.312 | 0.273 | 0.312 |
| L2 | Validation | 0.286 | 0.286 | 0.417 |
| L2 | In-distribution test | 0.133 | 0.143 | 0.242 |
| L2 | Real test | 0.336 | 0.303 | 0.312 |

No shuffled-label result exceeded the majority baseline by 0.10.
