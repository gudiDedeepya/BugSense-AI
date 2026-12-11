# Constraints: 1 <= n <= 10, -10^9 <= a_i, x <= 10^9. Input: n x, then n integers.

import random


def _edge_size(max_n: int, minimum: int = 2) -> int:
    """Choose an edge-case array size, allowing max_n to be one."""
    return random.randint(min(minimum, max_n), max_n)


def _edge_case(max_n: int, max_val: int) -> tuple[int, int, list[int]]:
    """Return one deliberately constructed edge case."""
    kind = random.choice(
        [
            "some_equal",
            "all_greater",
            "none_greater",
            "n_is_one",
            "x_is_maximum",
            "x_is_minimum",
        ]
    )

    if kind == "n_is_one":
        value = random.randint(-max_val, max_val)
        x = value + 1 if value < max_val else value - 1
        return 1, x, [value]

    if kind == "some_equal":
        n = random.randint(min(3, max_n), max_n)
        x = random.randint(-max_val + 1, max_val - 1)
        if n >= 3:
            arr = [x - 1, x, x + 1]
            arr.extend(
                random.randint(-max_val, max_val) for _ in range(n - 3)
            )
        else:
            arr = [x] * n
            if n == 2:
                arr[1] = x + 1
        return n, x, arr

    if kind == "all_greater":
        n = _edge_size(max_n)
        x = random.randint(-max_val, max_val - 1)
        arr = [random.randint(x + 1, max_val) for _ in range(n)]
        return n, x, arr

    if kind == "none_greater":
        n = _edge_size(max_n)
        x = random.randint(-max_val + 1, max_val)
        arr = [random.randint(-max_val, x - 1) for _ in range(n)]
        return n, x, arr

    if kind == "x_is_maximum":
        n = _edge_size(max_n)
        x = random.randint(-max_val + 1, max_val)
        arr = [x]
        arr.extend(random.randint(-max_val, x - 1) for _ in range(n - 1))
        return n, x, arr

    n = _edge_size(max_n)
    x = random.randint(-max_val, max_val - 1)
    arr = [x]
    arr.extend(random.randint(x + 1, max_val) for _ in range(n - 1))
    return n, x, arr


def generate(max_n: int = 10, max_val: int = 10**9) -> str:
    """Generate an input with frequent ties and occasional edge cases."""
    if max_n < 1:
        raise ValueError("max_n must be at least 1")
    if max_val < 1:
        raise ValueError("max_val must be at least 1")

    if random.random() < 0.25:
        n, x, arr = _edge_case(max_n, max_val)
    else:
        n = random.randint(1, max_n)
        arr = [random.randint(-max_val, max_val) for _ in range(n)]
        if random.random() < 0.5:
            x = random.randint(-max_val, max_val)
        else:
            x = random.choice(arr)

    return f"{n} {x}\n{' '.join(map(str, arr))}\n"
