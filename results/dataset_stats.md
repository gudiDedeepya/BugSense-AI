# Dataset statistics

## Rows per split

| Split | Rows |
| ----- | ---- |
| train | 13   |
| val   | 7    |
| test  | 16   |

## Rows per category per split

| Category           | Train | Val | Test | Total |
| ------------------ | ----- | --- | ---- | ----- |
| incorrect_operator | 3     | 2   | 3    | 8     |
| integer_overflow   | 0     | 1   | 0    | 1     |
| off_by_one         | 10    | 4   | 13   | 27    |

## Rows per operator

| Operator                  | Rows |
| ------------------------- | ---- |
| flip_boundary             | 6    |
| narrow_decl_type          | 1    |
| shift_index               | 6    |
| shift_loop_bound          | 10   |
| shift_loop_start          | 5    |
| swap_compound_assign      | 1    |
| swap_min_max              | 1    |
| swap_relational_direction | 6    |

## Problems per split

| Split | Problems |
| ----- | -------- |
| train | 1        |
| val   | 1        |
| test  | 1        |

## Mean failure rate per category

| Category           | Mean failure rate |
| ------------------ | ----------------- |
| incorrect_operator | 0.929167          |
| integer_overflow   | 0.600000          |
| off_by_one         | 0.808642          |

## Skipped and dropped items

| Counter                | Count |
| ---------------------- | ----- |
| records_read           | 41    |
| skipped_unvalidated    | 3     |
| skipped_unstable       | 2     |
| skipped_missing_file   | 0     |
| dropped_label_conflict | 0     |
| dropped_duplicate      | 0     |

## Low-support warning

**Warning:** Categories with fewer than 20 rows in train: incorrect_operator, integer_overflow, off_by_one
