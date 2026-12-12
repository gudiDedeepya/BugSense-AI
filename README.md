# BugSense AI

Predicts **why a C++ competitive-programming solution fails**, points to the suspicious lines, and (planned) uses an LLM to explain the bug and suggest a fix.

> **Status: work in progress.** The dataset pipeline works. Models, evaluation and the LLM step are not built yet.

## Idea

Real labelled wrong submissions are rare. So I make the labels myself:

1. Take a correct solution.
2. Inject one known bug (a "mutation") and record its category.
3. Check the bug is real: the mutant must give a different output from the original on generated inputs (differential testing).
4. Keep only stable results, so no random garbage from undefined behaviour.

## Bug categories (6 planned)

| Category | Example | Status |
|---|---|---|
| off_by_one | `<` to `<=`, loop bound +/- 1 | done |
| incorrect_operator | `&&` to `||`, `+=` to `-=` | done |
| array_indexing | wrong index or array size | done |
| integer_overflow | `long long` to `int` | done (very few rows so far) |
| missing_reset | removed `clear()` between test cases | planned |
| wrong_variable | one variable swapped for another | planned |

## Current dataset

- 7 problems, about 140 validated buggy programs (see `results/dataset_stats.md`)
- Split **by problem**, not by row, so the same problem never appears in both train and test
- Known limits: `integer_overflow` has almost no rows, and val/test are tiny. Do not trust any score until there are 20-30 problems.

## Pipeline

```
data/correct/<problem>/   correct solutions
data/generators/          random input generators (with edge cases)
data/brute/               independent brute-force checkers
src/mutators/             one file per bug category (tree-sitter based)
src/validate.py           kills or keeps each mutant, stability check
src/build_dataset.py      dedup, label-conflict check, split -> data/dataset.csv
src/pipeline.py           runs all of the above for a problem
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

- [x] Mutators: off_by_one, incorrect_operator, integer_overflow, array_indexing
- [x] Validation with stability check, dataset builder, tests
- [ ] More problems (20-30), mutators for missing_reset and wrong_variable
- [ ] Baselines: logistic regression, XGBoost
- [ ] Transformer models (CodeBERT, UniXcoder), 3 seeds each
- [ ] Line localization
- [ ] Small set of real wrong submissions to measure the synthetic-to-real gap
- [ ] LLM explanation and fix suggestion, then a small app

## Limitations

- Labels are synthetic, so real-world performance is unproven until tested on real submissions.
- Programs with undefined behaviour are dropped, so that kind of bug is under-represented.
- Files using `scanf`/`printf`, `#define` or loop macros are skipped by some mutators.