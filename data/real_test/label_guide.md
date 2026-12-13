# Label Guide

- `off_by_one`: `<`, `<=`, `>`, `>=` swap or `+/-1` on a bound or index.
- `array_indexing`: array size changed, index changed by more than 1, swapped dimensions, or one variable swapped for another when it is used as an array size, loop bound or index.
- `wrong_operator`: an operator swapped for another.
- `wrong_variable`: one variable replaced by another in a value computation (not a size, bound or index).
- `integer_overflow`: `int` to `long long` or a cast added/removed.
- `missing_reset`: a reset (`clear`, `fill`, assignment to the initial value) removed or missing.
- `other`: anything else or unsure.
