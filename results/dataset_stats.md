# Dataset statistics

## Rows per split

| Split | Rows |
| ----- | ---- |
| train | 28   |
| val   | 16   |
| test  | 7    |

## Rows per category per split

| Category           | Train | Val | Test | Total |
| ------------------ | ----- | --- | ---- | ----- |
| incorrect_operator | 6     | 3   | 2    | 11    |
| integer_overflow   | 0     | 0   | 1    | 1     |
| off_by_one         | 22    | 13  | 4    | 39    |

## Rows per operator

| Operator                  | Rows |
| ------------------------- | ---- |
| flip_boundary             | 9    |
| narrow_decl_type          | 1    |
| shift_index               | 9    |
| shift_loop_bound          | 14   |
| shift_loop_start          | 7    |
| swap_compound_assign      | 1    |
| swap_min_max              | 1    |
| swap_relational_direction | 9    |

## Problems per split

| Split | Problems |
| ----- | -------- |
| train | 2        |
| val   | 1        |
| test  | 1        |

## Mean failure rate per category

| Category           | Mean failure rate |
| ------------------ | ----------------- |
| incorrect_operator | 0.909091          |
| integer_overflow   | 0.600000          |
| off_by_one         | 0.782051          |

## Skipped and dropped items

| Counter                | Count |
| ---------------------- | ----- |
| records_read           | 59    |
| skipped_unvalidated    | 3     |
| skipped_unstable       | 5     |
| skipped_missing_file   | 0     |
| dropped_label_conflict | 0     |
| dropped_duplicate      | 0     |

## Low-support warning

**Warning:** Categories with fewer than 20 rows in train: incorrect_operator, integer_overflow
