# Dataset statistics

## Rows per split

| Split | Rows |
| ----- | ---- |
| train | 5    |
| val   | 0    |
| test  | 0    |

## Rows per category per split

| Category         | Train | Val | Test | Total |
| ---------------- | ----- | --- | ---- | ----- |
| integer_overflow | 1     | 0   | 0    | 1     |
| off_by_one       | 4     | 0   | 0    | 4     |

## Rows per operator

| Operator         | Rows |
| ---------------- | ---- |
| flip_boundary    | 1    |
| narrow_decl_type | 1    |
| shift_loop_bound | 2    |
| shift_loop_start | 1    |

## Problems per split

| Split | Problems |
| ----- | -------- |
| train | 1        |
| val   | 0        |
| test  | 0        |

## Mean failure rate per category

| Category         | Mean failure rate |
| ---------------- | ----------------- |
| integer_overflow | 0.580000          |
| off_by_one       | 1.000000          |

## Skipped and dropped items

| Counter                | Count |
| ---------------------- | ----- |
| records_read           | 6     |
| skipped_unvalidated    | 1     |
| skipped_unstable       | 0     |
| skipped_missing_file   | 0     |
| dropped_label_conflict | 0     |
| dropped_duplicate      | 0     |

## Low-support warning

**Warning:** Categories with fewer than 20 rows in train: integer_overflow, off_by_one
