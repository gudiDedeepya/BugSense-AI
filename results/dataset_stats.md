# Dataset statistics

## Rows per split

| Split | Rows |
| ----- | ---- |
| train | 14   |
| val   | 0    |
| test  | 0    |

## Rows per category per split

| Category         | Train | Val | Test | Total |
| ---------------- | ----- | --- | ---- | ----- |
| integer_overflow | 1     | 0   | 0    | 1     |
| off_by_one       | 13    | 0   | 0    | 13    |

## Rows per operator

| Operator         | Rows |
| ---------------- | ---- |
| flip_boundary    | 1    |
| narrow_decl_type | 1    |
| shift_index      | 3    |
| shift_loop_bound | 6    |
| shift_loop_start | 3    |

## Problems per split

| Split | Problems |
| ----- | -------- |
| train | 2        |
| val   | 0        |
| test  | 0        |

## Mean failure rate per category

| Category         | Mean failure rate |
| ---------------- | ----------------- |
| integer_overflow | 0.580000          |
| off_by_one       | 0.827692          |

## Skipped and dropped items

| Counter                | Count |
| ---------------------- | ----- |
| records_read           | 18    |
| skipped_unvalidated    | 1     |
| skipped_unstable       | 3     |
| skipped_missing_file   | 0     |
| dropped_label_conflict | 0     |
| dropped_duplicate      | 0     |

## Low-support warning

**Warning:** Categories with fewer than 20 rows in train: integer_overflow, off_by_one
