# TF-IDF Baseline v1

> **How to read this:** real-test numbers are on Runtime Error bugs only, with `other` excluded.

Models use `random_state=0`; bootstrap CIs use 1000 resamples with seed 0.

Detected columns: code=`code`, category=`category`, source=`source`.

Real-test rows: **47/90 used**.

Dropped real-test labels (rows):

| Label | Rows dropped |
| --- | ---: |
| missing_reset | 3 |
| other | 38 |
| wrong_operator | 2 |

## Configuration A — synthetic only

Training rows: **101**; trained classes: **3** (array_indexing, off_by_one, wrong_operator).

### Majority-class baseline

##### Validation

Rows: **38**; classes present: **5** (array_indexing, off_by_one, wrong_operator, wrong_variable, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.155 | [0.124, 0.176] | 0.632 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.000 | 0.000 | 0.000 |
| off_by_one | 0.632 | 1.000 | 0.774 |
| wrong_operator | 0.000 | 0.000 | 0.000 |
| wrong_variable | 0.000 | 0.000 | 0.000 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 24 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 10 | 0 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### In-distribution test

Rows: **26**; classes present: **5** (array_indexing, off_by_one, wrong_operator, wrong_variable, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.140 | [0.103, 0.169] | 0.538 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.000 | 0.000 | 0.000 |
| off_by_one | 0.538 | 1.000 | 0.700 |
| wrong_operator | 0.000 | 0.000 | 0.000 |
| wrong_variable | 0.000 | 0.000 | 0.000 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 14 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### Real test

Rows: **47**; classes present: **4** (array_indexing, off_by_one, wrong_variable, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.121 | [0.088, 0.154] | 0.319 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.000 | 0.000 | 0.000 |
| off_by_one | 0.319 | 1.000 | 0.484 |
| wrong_variable | 0.000 | 0.000 | 0.000 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 18 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 15 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Character TF-IDF + LogisticRegression

##### Validation

Rows: **38**; classes present: **5** (array_indexing, off_by_one, wrong_operator, wrong_variable, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.313 | [0.248, 0.365] | 0.763 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.000 | 0.000 | 0.000 |
| off_by_one | 0.759 | 0.917 | 0.830 |
| wrong_operator | 0.778 | 0.700 | 0.737 |
| wrong_variable | 0.000 | 0.000 | 0.000 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 22 | 2 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 3 | 7 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### In-distribution test

Rows: **26**; classes present: **5** (array_indexing, off_by_one, wrong_operator, wrong_variable, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.192 | [0.121, 0.271] | 0.577 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.000 | 0.000 | 0.000 |
| off_by_one | 0.583 | 1.000 | 0.737 |
| wrong_operator | 0.500 | 0.143 | 0.222 |
| wrong_variable | 0.000 | 0.000 | 0.000 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 14 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 6 | 1 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### Real test

Rows: **47**; classes present: **4** (array_indexing, off_by_one, wrong_variable, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.121 | [0.082, 0.159] | 0.298 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.000 | 0.000 | 0.000 |
| off_by_one | 0.326 | 0.933 | 0.483 |
| wrong_variable | 0.000 | 0.000 | 0.000 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 16 | 2 | 0 | 0 | 0 | 0 |
| off_by_one | 1 | 14 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 6 | 1 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |


## Configuration B — synthetic + prgbench

Training rows: **153**; trained classes: **6** (array_indexing, integer_overflow, missing_reset, off_by_one, wrong_operator, wrong_variable).

### Majority-class baseline

##### Validation

Rows: **38**; classes present: **5** (array_indexing, off_by_one, wrong_operator, wrong_variable, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.155 | [0.124, 0.176] | 0.632 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.000 | 0.000 | 0.000 |
| off_by_one | 0.632 | 1.000 | 0.774 |
| wrong_operator | 0.000 | 0.000 | 0.000 |
| wrong_variable | 0.000 | 0.000 | 0.000 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 24 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 10 | 0 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### In-distribution test

Rows: **26**; classes present: **5** (array_indexing, off_by_one, wrong_operator, wrong_variable, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.140 | [0.103, 0.169] | 0.538 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.000 | 0.000 | 0.000 |
| off_by_one | 0.538 | 1.000 | 0.700 |
| wrong_operator | 0.000 | 0.000 | 0.000 |
| wrong_variable | 0.000 | 0.000 | 0.000 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 14 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### Real test

Rows: **47**; classes present: **4** (array_indexing, off_by_one, wrong_variable, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.121 | [0.088, 0.154] | 0.319 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.000 | 0.000 | 0.000 |
| off_by_one | 0.319 | 1.000 | 0.484 |
| wrong_variable | 0.000 | 0.000 | 0.000 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 18 | 0 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 15 | 0 | 0 | 0 | 0 | 0 |
| wrong_operator | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Character TF-IDF + LogisticRegression

##### Validation

Rows: **38**; classes present: **5** (array_indexing, off_by_one, wrong_operator, wrong_variable, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.244 | [0.176, 0.303] | 0.553 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.000 | 0.000 | 0.000 |
| off_by_one | 1.000 | 0.583 | 0.737 |
| wrong_operator | 0.368 | 0.700 | 0.483 |
| wrong_variable | 0.000 | 0.000 | 0.000 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 0 | 1 | 1 | 0 | 0 | 0 |
| off_by_one | 0 | 14 | 9 | 1 | 0 | 0 | 0 |
| wrong_operator | 0 | 0 | 7 | 3 | 0 | 0 | 0 |
| wrong_variable | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### In-distribution test

Rows: **26**; classes present: **5** (array_indexing, off_by_one, wrong_operator, wrong_variable, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.133 | [0.053, 0.216] | 0.308 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.000 | 0.000 | 0.000 |
| off_by_one | 1.000 | 0.143 | 0.250 |
| wrong_operator | 0.273 | 0.857 | 0.414 |
| wrong_variable | 0.000 | 0.000 | 0.000 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 2 | 11 | 1 | 0 | 0 | 0 |
| wrong_operator | 0 | 0 | 6 | 1 | 0 | 0 | 0 |
| wrong_variable | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| integer_overflow | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

##### Real test

Rows: **47**; classes present: **4** (array_indexing, off_by_one, wrong_variable, integer_overflow).

| Macro-F1 | 95% bootstrap CI | Accuracy |
| ---: | --- | ---: |
| 0.113 | [0.000, 0.210] | 0.064 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| array_indexing | 0.000 | 0.000 | 0.000 |
| off_by_one | 0.500 | 0.067 | 0.118 |
| wrong_variable | 0.400 | 0.286 | 0.333 |
| integer_overflow | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted label):

| True \ Predicted | array_indexing | off_by_one | wrong_operator | wrong_variable | integer_overflow | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| array_indexing | 0 | 1 | 17 | 0 | 0 | 0 | 0 |
| off_by_one | 0 | 1 | 11 | 3 | 0 | 0 | 0 |
| wrong_operator | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wrong_variable | 0 | 0 | 5 | 2 | 0 | 0 | 0 |
| integer_overflow | 0 | 0 | 7 | 0 | 0 | 0 | 0 |
| missing_reset | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

