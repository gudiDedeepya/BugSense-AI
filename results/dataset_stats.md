# Dataset statistics

## Rows per split

| Split | Rows |
| ----- | ---- |
| train | 3083 |
| val   | 661  |
| test  | 661  |

## Rows per category per split

| Category           | Train | Val | Test | Total |
| ------------------ | ----- | --- | ---- | ----- |
| array_indexing     | 663   | 170 | 172  | 1005  |
| incorrect_operator | 721   | 131 | 147  | 999   |
| integer_overflow   | 30    | 18  | 12   | 60    |
| missing_reset      | 12    | 12  | 8    | 32    |
| off_by_one         | 731   | 226 | 208  | 1165  |
| wrong_variable     | 926   | 104 | 114  | 1144  |

## Rows per category by outcome

| Category           | killed_wrong_output | killed_runtime_error | killed_timeout | Total |
| ------------------ | ------------------- | -------------------- | -------------- | ----- |
| array_indexing     | 734                 | 172                  | 99             | 1005  |
| incorrect_operator | 843                 | 91                   | 65             | 999   |
| integer_overflow   | 60                  | 0                    | 0              | 60    |
| missing_reset      | 31                  | 0                    | 1              | 32    |
| off_by_one         | 819                 | 266                  | 80             | 1165  |
| wrong_variable     | 1047                | 63                   | 34             | 1144  |

## Rows per operator

| Operator                  | Rows |
| ------------------------- | ---- |
| change_index_variable     | 427  |
| constant_index            | 199  |
| drop_ll_cast              | 4    |
| flip_boundary             | 193  |
| narrow_cast_type          | 4    |
| narrow_decl_type          | 49   |
| narrow_template_arg       | 3    |
| remove_reset              | 32   |
| scale_index               | 351  |
| shift_index               | 596  |
| shift_loop_bound          | 281  |
| shift_loop_start          | 95   |
| shrink_container_size     | 22   |
| swap_arithmetic_add_sub   | 145  |
| swap_arithmetic_mul_div   | 133  |
| swap_compound_assign      | 61   |
| swap_dimensions           | 6    |
| swap_equality             | 167  |
| swap_logical              | 65   |
| swap_min_max              | 36   |
| swap_relational_direction | 392  |
| swap_variable             | 1144 |

## Problems per split

| Split | Problems |
| ----- | -------- |
| train | 41       |
| val   | 20       |
| test  | 16       |

## Mean failure rate per category

| Category           | Mean failure rate |
| ------------------ | ----------------- |
| array_indexing     | 0.698673          |
| incorrect_operator | 0.725392          |
| integer_overflow   | 0.764444          |
| missing_reset      | 0.937500          |
| off_by_one         | 0.724206          |
| wrong_variable     | 0.679749          |

## Skipped and dropped items

| Counter                | Count |
| ---------------------- | ----- |
| records_read           | 5907  |
| skipped_infra_error    | 0     |
| skipped_unvalidated    | 1231  |
| skipped_unstable       | 271   |
| skipped_missing_file   | 0     |
| dropped_label_conflict | 0     |
| dropped_duplicate      | 0     |

## Low-support warning

**Warning:** Categories with fewer than 20 rows in train: missing_reset
