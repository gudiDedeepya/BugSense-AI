# BugSense AI

Predicts **why a C++ competitive-programming solution fails**, points to the suspicious lines, and (planned) uses an LLM to explain the bug and suggest a fix.

> **Status: dataset and pipeline implemented; modeling is still in progress.** No model results are reported here.

## Idea

Real labelled wrong submissions are rare. So I make the labels myself:

1. Take a correct solution.
2. Inject one known bug (a "mutation") and record its category.
3. Check the bug is real: the mutant must give a different output from the original on generated inputs (differential testing).
4. Keep only stable results, so no random garbage from undefined behaviour.

## Bug categories

| Category | Example | Status |
|---|---|---|
| off_by_one | `<` to `<=`, loop bound +/- 1 | implemented |
| incorrect_operator | `&&` to `||`, `+=` to `-=` | implemented |
| array_indexing | wrong index or array size | implemented |
| integer_overflow | `long long` to `int` | implemented |
| missing_reset | removed reset between test cases | implemented |
| wrong_variable | one variable swapped for another | implemented |

## Current dataset

- **77 problems**:
  - 15 hand-written problems with brute-force checkers and input generators
  - 16 hand-built overflow/reset problems, each with three correct solutions
  - 46 imported CodeContests problems, validated against their saved tests
- **4,405 validated buggy programs**, labeled by the injected bug:

  | Category | Programs |
  |---|---:|
  | `off_by_one` | 1,165 |
  | `wrong_variable` | 1,144 |
  | `array_indexing` | 1,005 |
  | `incorrect_operator` | 999 |
  | `integer_overflow` | 60 |
  | `missing_reset` | 32 |

- A mutant is kept only when validation demonstrates that it fails a test. Labels identify the injected bug, not an automatically inferred diagnosis.
- Splits are by problem, never by row: **41 train / 20 val / 16 test**. The assignment is frozen in [`data/splits_frozen.json`](data/splits_frozen.json).
- The real test set contains 90 hand-labeled BugNet submissions. It has one labeler, is not redistributed because its license is unclear, and is used only to measure the synthetic-to-real gap.
- Known limits: `integer_overflow` and `missing_reset` remain small (12 and 8 rows, respectively, in test), so estimates for these categories have wide confidence intervals. Toy problems are over-represented in both categories. The real test labels have only one labeler.

### CodeContests attribution and regeneration

The imported problems and tests are from **CodeContests by DeepMind**, attributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license. The separate BugNet real-test submissions are not redistributed.

To fetch and import CodeContests data, regenerate mutation/validation data, and rebuild the dataset:

```powershell
python -m src.external.fetch_code_contests --problems 50
python -m src.external.import_cc
python -m src.freeze_splits --force
python -m src.pipeline
```

Re-freeze the splits after importing new problems so every dataset problem has an explicit assignment. The `--force` flag replaces the existing frozen split file.

## Pipeline

```
data/correct/<problem>/   correct solutions
data/generators/          random input generators (with edge cases)
data/brute/               independent brute-force checkers
src/mutators/             one file per bug category (tree-sitter based)
src/validate.py           kills or keeps each mutant, stability check
src/build_dataset.py      dedup, label-conflict check, frozen split -> data/dataset.csv
src/freeze_splits.py      create problem-level splits and check leakage
src/pipeline.py           runs mutation generation, validation and dataset build
```

## Run it

Needs Python 3 and a C++ compiler (g++) on PATH.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest
python -m src.pipeline --help
```

## Roadmap

- [x] Six mutation categories and validation with stability checks
- [x] Synthetic dataset, CodeContests import, and frozen problem-level splits
- [ ] Baselines: logistic regression, XGBoost
- [ ] Transformer models (CodeBERT, UniXcoder), 3 seeds each
- [ ] Line localization
- [x] Small real-submission set for measuring the synthetic-to-real gap
- [ ] LLM explanation and fix suggestion, then a small app

## Limitations

- Labels are synthetic, so real-world performance is unproven until tested on real submissions.
- Programs with undefined behaviour are dropped, so that kind of bug is under-represented.
- Files using `scanf`/`printf`, `#define` or loop macros are skipped by some mutators.