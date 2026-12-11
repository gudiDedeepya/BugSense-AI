# Dataset statistics

## Rows per split

| Split | Rows |
| ----- | ---- |
| train | 44   |
| val   | 7    |
| test  | 29   |

## Rows per category per split

| Category           | Train | Val | Test | Total |
| ------------------ | ----- | --- | ---- | ----- |
| incorrect_operator | 9     | 2   | 7    | 18    |
| integer_overflow   | 0     | 1   | 0    | 1     |
| off_by_one         | 35    | 4   | 22   | 61    |

## Rows per operator

| Operator                  | Rows |
| ------------------------- | ---- |
| flip_boundary             | 13   |
| narrow_decl_type          | 1    |
| shift_index               | 21   |
| shift_loop_bound          | 18   |
| shift_loop_start          | 9    |
| swap_compound_assign      | 1    |
| swap_equality             | 1    |
| swap_logical              | 1    |
| swap_min_max              | 1    |
| swap_relational_direction | 14   |

## Problems per split

| Split | Problems |
| ----- | -------- |
| train | 3        |
| val   | 1        |
| test  | 1        |

## Mean failure rate per category

| Category           | Mean failure rate |
| ------------------ | ----------------- |
| incorrect_operator | 0.853704          |
| integer_overflow   | 0.600000          |
| off_by_one         | 0.739891          |

## Skipped and dropped items

| Counter                | Count |
| ---------------------- | ----- |
| records_read           | 89    |
| skipped_unvalidated    | 4     |
| skipped_unstable       | 5     |
| skipped_missing_file   | 0     |
| dropped_label_conflict | 0     |
| dropped_duplicate      | 0     |

## Low-support warning

**Warning:** Categories with fewer than 20 rows in train: incorrect_operator, integer_overflow
