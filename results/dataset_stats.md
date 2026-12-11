# Dataset statistics

## Rows per split

| Split | Rows |
| ----- | ---- |
| train | 93   |
| val   | 7    |
| test  | 7    |

## Rows per category per split

| Category           | Train | Val | Test | Total |
| ------------------ | ----- | --- | ---- | ----- |
| incorrect_operator | 20    | 2   | 2    | 24    |
| integer_overflow   | 0     | 0   | 1    | 1     |
| off_by_one         | 73    | 5   | 4    | 82    |

## Rows per operator

| Operator                  | Rows |
| ------------------------- | ---- |
| flip_boundary             | 16   |
| narrow_decl_type          | 1    |
| shift_index               | 30   |
| shift_loop_bound          | 25   |
| shift_loop_start          | 11   |
| swap_compound_assign      | 1    |
| swap_equality             | 3    |
| swap_logical              | 1    |
| swap_min_max              | 1    |
| swap_relational_direction | 18   |

## Problems per split

| Split | Problems |
| ----- | -------- |
| train | 5        |
| val   | 1        |
| test  | 1        |

## Mean failure rate per category

| Category           | Mean failure rate |
| ------------------ | ----------------- |
| incorrect_operator | 0.804167          |
| integer_overflow   | 0.600000          |
| off_by_one         | 0.752846          |

## Skipped and dropped items

| Counter                | Count |
| ---------------------- | ----- |
| records_read           | 119   |
| skipped_unvalidated    | 6     |
| skipped_unstable       | 6     |
| skipped_missing_file   | 0     |
| dropped_label_conflict | 0     |
| dropped_duplicate      | 0     |

## Low-support warning

**Warning:** Categories with fewer than 20 rows in train: integer_overflow
