# Constraints: 2 <= n <= 10, -10^9 <= a_i <= 10^9. Input: n, then n integers.

import random


def _edge_size(max_n: int, minimum: int = 2) -> int:
    """Choose an edge-case size within the supported array limits."""
    return random.randint(min(minimum, max_n), max_n)


def _edge_case(max_n: int, max_val: int) -> list[int]:
    """Construct one selected second-maximum edge case."""
    kinds = [
        "two_different",
        "two_equal",
        "all_equal",
        "all_negative",
        "strictly_increasing",
        "strictly_decreasing",
    ]
    if max_n >= 3:
        kinds.extend(["maximum_repeated", "second_maximum_repeated"])
    kind = random.choice(kinds)

    if kind == "two_different":
        lower = random.randint(-max_val, max_val - 1)
        higher = random.randint(lower + 1, max_val)
        values = [lower, higher]
        if random.random() < 0.5:
            values.reverse()
        return values

    if kind == "two_equal":
        value = random.randint(-max_val, max_val)
        return [value, value]

    if kind == "all_equal":
        n = random.randint(min(3, max_n), max_n)
        return [random.randint(-max_val, max_val)] * n

    if kind == "maximum_repeated":
        n = _edge_size(max_n, 3)
        maximum = random.randint(-max_val + 1, max_val)
        second = random.randint(-max_val, maximum - 1)
        values = [maximum, maximum, second]
        values.extend(
            random.randint(-max_val, maximum) for _ in range(n - 3)
        )
        return values

    if kind == "second_maximum_repeated":
        n = _edge_size(max_n, 3)
        maximum = random.randint(-max_val + 1, max_val)
        second = random.randint(-max_val, maximum - 1)
        return [maximum, *([second] * (n - 1))]

    if kind == "all_negative":
        n = random.randint(2, max_n)
        return [random.randint(-max_val, -1) for _ in range(n)]

    available_values = min(max_n, max_val + 1)
    n = random.randint(min(2, available_values), available_values)
    values = sorted(random.sample(range(max_val + 1), n))
    if kind == "strictly_decreasing":
        values.reverse()
    return values


def generate(max_n: int = 10, max_val: int = 10**9) -> str:
    """Generate an array input with occasional edge cases and frequent ties."""
    if max_n < 2:
        raise ValueError("max_n must be at least 2")
    if max_val < 1:
        raise ValueError("max_val must be at least 1")

    if random.random() < 0.30:
        values = _edge_case(max_n, max_val)
    else:
        n = random.randint(2, max_n)
        value_limit = min(5, max_val) if random.random() < 0.5 else max_val
        values = [
            random.randint(-value_limit, value_limit) for _ in range(n)
        ]

    return f"{len(values)}\n{' '.join(map(str, values))}\n"
