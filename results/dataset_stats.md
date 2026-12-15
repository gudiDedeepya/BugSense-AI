# Dataset statistics

## Rows per split

| Split | Rows |
| ----- | ---- |
| train | 367  |
| val   | 41   |
| test  | 59   |

## Rows per category per split

| Category           | Train | Val | Test | Total |
| ------------------ | ----- | --- | ---- | ----- |
| array_indexing     | 133   | 13  | 23   | 169   |
| incorrect_operator | 46    | 7   | 7    | 60    |
| integer_overflow   | 12    | 4   | 3    | 19    |
| missing_reset      | 1     | 0   | 2    | 3     |
| off_by_one         | 130   | 16  | 22   | 168   |
| wrong_variable     | 45    | 1   | 2    | 48    |

## Rows per category by outcome

| Category           | killed_wrong_output | killed_runtime_error | killed_timeout | Total |
| ------------------ | ------------------- | -------------------- | -------------- | ----- |
| array_indexing     | 90                  | 43                   | 36             | 169   |
| incorrect_operator | 59                  | 0                    | 1              | 60    |
| integer_overflow   | 19                  | 0                    | 0              | 19    |
| missing_reset      | 3                   | 0                    | 0              | 3     |
| off_by_one         | 67                  | 85                   | 16             | 168   |
| wrong_variable     | 46                  | 2                    | 0              | 48    |

## Rows per operator

| Operator                  | Rows |
| ------------------------- | ---- |
| change_index_variable     | 53   |
| constant_index            | 53   |
| drop_ll_cast              | 4    |
| flip_boundary             | 30   |
| narrow_cast_type          | 4    |
| narrow_decl_type          | 11   |
| remove_reset              | 3    |
| scale_index               | 53   |
| shift_index               | 64   |
| shift_loop_bound          | 52   |
| shift_loop_start          | 22   |
| shrink_container_size     | 9    |
| swap_arithmetic_add_sub   | 2    |
| swap_arithmetic_mul_div   | 2    |
| swap_compound_assign      | 4    |
| swap_dimensions           | 1    |
| swap_equality             | 5    |
| swap_logical              | 1    |
| swap_min_max              | 1    |
| swap_relational_direction | 45   |
| swap_variable             | 48   |

## Problems per split

| Split | Problems |
| ----- | -------- |
| train | 11       |
| val   | 2        |
| test  | 2        |

## Mean failure rate per category

| Category           | Mean failure rate |
| ------------------ | ----------------- |
| array_indexing     | 0.760750          |
| incorrect_operator | 0.844444          |
| integer_overflow   | 0.682456          |
| missing_reset      | 0.833333          |
| off_by_one         | 0.813690          |
| wrong_variable     | 0.796528          |

## Skipped and dropped items

| Counter                | Count |
| ---------------------- | ----- |
| records_read           | 492   |
| skipped_infra_error    | 0     |
| skipped_unvalidated    | 25    |
| skipped_unstable       | 0     |
| skipped_missing_file   | 0     |
| dropped_label_conflict | 0     |
| dropped_duplicate      | 0     |

## Low-support warning

**Warning:** Categories with fewer than 20 rows in train: integer_overflow, missing_reset
