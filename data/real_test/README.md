# BugSense Real-Test Set

- Source: BugNet (`alexjercan/bugnet`), C++ test split; the dataset page does not state a license.
- Only Runtime Error rows from the BugNet pilot are included.
- One labeler (me).
- Rows were sampled using rule suggestions (stratified, not random).
- All matched labeled rows are kept; no rows are removed by diff length or class support.
- Classes with fewer than 7 rows are marked `reportable_class=False` and are not reported in supported-class summaries.
- `n_changed_lines` is informational and does not filter rows.
