# Dataset statistics

## Rows per split

| Split | Rows |
| ----- | ---- |
| train | 155  |
| val   | 70   |
| test  | 73   |

## Rows per category per split

| Category           | Train | Val | Test | Total |
| ------------------ | ----- | --- | ---- | ----- |
| array_indexing     | 48    | 27  | 31   | 106   |
| incorrect_operator | 23    | 6   | 8    | 37    |
| integer_overflow   | 7     | 0   | 3    | 10    |
| off_by_one         | 57    | 26  | 29   | 112   |
| wrong_variable     | 20    | 11  | 2    | 33    |

## Rows per operator

| Operator                  | Rows |
| ------------------------- | ---- |
| change_index_variable     | 28   |
| constant_index            | 35   |
| drop_ll_cast              | 2    |
| flip_boundary             | 18   |
| narrow_cast_type          | 2    |
| narrow_decl_type          | 6    |
| scale_index               | 35   |
| shift_index               | 46   |
| shift_loop_bound          | 33   |
| shift_loop_start          | 15   |
| shrink_container_size     | 8    |
| swap_arithmetic_mul_div   | 2    |
| swap_compound_assign      | 3    |
| swap_equality             | 3    |
| swap_logical              | 1    |
| swap_min_max              | 1    |
| swap_relational_direction | 27   |
| swap_variable             | 33   |

## Problems per split

| Split | Problems |
| ----- | -------- |
| train | 6        |
| val   | 2        |
| test  | 2        |

## Mean failure rate per category

| Category           | Mean failure rate |
| ------------------ | ----------------- |
| array_indexing     | 0.761635          |
| incorrect_operator | 0.872072          |
| integer_overflow   | 0.846667          |
| off_by_one         | 0.804167          |
| wrong_variable     | 0.759596          |

## Skipped and dropped items

| Counter                | Count |
| ---------------------- | ----- |
| records_read           | 310   |
| skipped_infra_error    | 0     |
| skipped_unvalidated    | 12    |
| skipped_unstable       | 0     |
| skipped_missing_file   | 0     |
| dropped_label_conflict | 0     |
| dropped_duplicate      | 0     |

## Low-support warning

**Warning:** Categories with fewer than 20 rows in train: integer_overflow
