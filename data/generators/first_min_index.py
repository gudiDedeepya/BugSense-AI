# Constraints: 1 <= n <= 10, -10^9 <= a_i <= 10^9. Input: n, then n integers.

import random


def _edge_size(max_n: int, minimum: int = 2) -> int:
    """Choose an edge-case size, allowing max_n to be one."""
    return random.randint(min(minimum, max_n), max_n)


def _edge_case(max_n: int, max_val: int) -> list[int]:
    """Construct exactly one selected edge-case scenario."""
    kind = random.choice(
        [
            "n_is_one",
            "tied_minimum",
            "minimum_first",
            "minimum_last",
            "all_equal",
            "strictly_increasing",
            "strictly_decreasing",
        ]
    )

    if kind == "n_is_one":
        return [random.randint(-max_val, max_val)]

    if kind == "tied_minimum":
        n = _edge_size(max_n)
        minimum = random.randint(-max_val, max_val - 1)
        values = [random.randint(minimum + 1, max_val) for _ in range(n)]
        for index in random.sample(range(n), min(2, n)):
            values[index] = minimum
        return values

    if kind == "minimum_first":
        n = _edge_size(max_n)
        minimum = random.randint(-max_val, max_val - 1)
        return [
            minimum,
            *(random.randint(minimum + 1, max_val) for _ in range(n - 1)),
        ]

    if kind == "minimum_last":
        n = _edge_size(max_n)
        minimum = random.randint(-max_val, max_val - 1)
        values = [
            *(random.randint(minimum + 1, max_val) for _ in range(n - 1)),
            minimum,
        ]
        if n >= 3:
            values[0] = values[1] = minimum + 1
        return values

    if kind == "all_equal":
        n = random.randint(1, max_n)
        return [random.randint(-max_val, max_val)] * n

    available_values = min(max_n, 2 * max_val + 1)
    n = random.randint(min(2, available_values), available_values)
    values = sorted(random.sample(range(-max_val, max_val + 1), n))
    if kind == "strictly_decreasing":
        values.reverse()
    return values


def generate(max_n: int = 10, max_val: int = 10**9) -> str:
    """Generate an array input with deliberate and frequent minimum ties."""
    if max_n < 1:
        raise ValueError("max_n must be at least 1")
    if max_val < 1:
        raise ValueError("max_val must be at least 1")

    if random.random() < 0.30:
        values = _edge_case(max_n, max_val)
    else:
        n = random.randint(1, max_n)
        value_limit = min(5, max_val) if random.random() < 0.5 else max_val
        values = [
            random.randint(-value_limit, value_limit) for _ in range(n)
        ]

    return f"{len(values)}\n{' '.join(map(str, values))}\n"
