# Dataset statistics

## Rows per split

| Split | Rows |
| ----- | ---- |
| train | 20   |
| val   | 0    |
| test  | 0    |

## Rows per category per split

| Category           | Train | Val | Test | Total |
| ------------------ | ----- | --- | ---- | ----- |
| incorrect_operator | 5     | 0   | 0    | 5     |
| integer_overflow   | 1     | 0   | 0    | 1     |
| off_by_one         | 14    | 0   | 0    | 14    |

## Rows per operator

| Operator                  | Rows |
| ------------------------- | ---- |
| flip_boundary             | 3    |
| narrow_decl_type          | 1    |
| shift_index               | 2    |
| shift_loop_bound          | 6    |
| shift_loop_start          | 3    |
| swap_compound_assign      | 1    |
| swap_min_max              | 1    |
| swap_relational_direction | 3    |

## Problems per split

| Split | Problems |
| ----- | -------- |
| train | 2        |
| val   | 0        |
| test  | 0        |

## Mean failure rate per category

| Category           | Mean failure rate |
| ------------------ | ----------------- |
| incorrect_operator | 1.000000          |
| integer_overflow   | 0.600000          |
| off_by_one         | 0.833333          |

## Skipped and dropped items

| Counter                | Count |
| ---------------------- | ----- |
| records_read           | 23    |
| skipped_unvalidated    | 1     |
| skipped_unstable       | 2     |
| skipped_missing_file   | 0     |
| dropped_label_conflict | 0     |
| dropped_duplicate      | 0     |

## Low-support warning

**Warning:** Categories with fewer than 20 rows in train: incorrect_operator, integer_overflow, off_by_one
