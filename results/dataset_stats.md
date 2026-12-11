# Dataset statistics

## Rows per split

| Split | Rows |
| ----- | ---- |
| train | 128  |
| val   | 7    |
| test  | 7    |

## Rows per category per split

| Category           | Train | Val | Test | Total |
| ------------------ | ----- | --- | ---- | ----- |
| array_indexing     | 35    | 0   | 0    | 35    |
| incorrect_operator | 20    | 2   | 2    | 24    |
| integer_overflow   | 0     | 0   | 1    | 1     |
| off_by_one         | 73    | 5   | 4    | 82    |

## Rows per operator

| Operator                  | Rows |
| ------------------------- | ---- |
| change_index_variable     | 11   |
| constant_index            | 12   |
| flip_boundary             | 14   |
| narrow_decl_type          | 1    |
| scale_index               | 11   |
| shift_index               | 33   |
| shift_loop_bound          | 24   |
| shift_loop_start          | 11   |
| shrink_container_size     | 1    |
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
| array_indexing     | 0.714286          |
| incorrect_operator | 0.806944          |
| integer_overflow   | 0.550000          |
| off_by_one         | 0.758740          |

## Skipped and dropped items

| Counter                | Count |
| ---------------------- | ----- |
| records_read           | 158   |
| skipped_unvalidated    | 6     |
| skipped_unstable       | 10    |
| skipped_missing_file   | 0     |
| dropped_label_conflict | 0     |
| dropped_duplicate      | 0     |

## Low-support warning

**Warning:** Categories with fewer than 20 rows in train: integer_overflow
