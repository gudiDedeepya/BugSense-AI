# Dataset statistics

## Rows per split

| Split | Rows |
| ----- | ---- |
| train | 73   |
| val   | 7    |
| test  | 7    |

## Rows per category per split

| Category           | Train | Val | Test | Total |
| ------------------ | ----- | --- | ---- | ----- |
| incorrect_operator | 16    | 2   | 2    | 20    |
| integer_overflow   | 0     | 1   | 0    | 1     |
| off_by_one         | 57    | 4   | 5    | 66    |

## Rows per operator

| Operator                  | Rows |
| ------------------------- | ---- |
| flip_boundary             | 13   |
| narrow_decl_type          | 1    |
| shift_index               | 25   |
| shift_loop_bound          | 19   |
| shift_loop_start          | 9    |
| swap_compound_assign      | 1    |
| swap_equality             | 2    |
| swap_logical              | 1    |
| swap_min_max              | 1    |
| swap_relational_direction | 15   |

## Problems per split

| Split | Problems |
| ----- | -------- |
| train | 4        |
| val   | 1        |
| test  | 1        |

## Mean failure rate per category

| Category           | Mean failure rate |
| ------------------ | ----------------- |
| incorrect_operator | 0.815000          |
| integer_overflow   | 0.600000          |
| off_by_one         | 0.717172          |

## Skipped and dropped items

| Counter                | Count |
| ---------------------- | ----- |
| records_read           | 98    |
| skipped_unvalidated    | 6     |
| skipped_unstable       | 5     |
| skipped_missing_file   | 0     |
| dropped_label_conflict | 0     |
| dropped_duplicate      | 0     |

## Low-support warning

**Warning:** Categories with fewer than 20 rows in train: incorrect_operator, integer_overflow
