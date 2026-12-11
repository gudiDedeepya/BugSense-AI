# Constraints: 1 <= n <= 10, 0 <= k <= 20, -10^9 <= a_i <= 10^9. Input: n k, then n integers.

import random


def _edge_case(max_n: int) -> tuple[int, int]:
    """Choose one deliberate rotation edge case."""
    kinds = [
        "k_zero",
        "k_equals_n",
        "k_equals_twice_n",
        "k_greater_than_n",
        "k_equals_n_minus_one",
        "k_one",
        "n_is_one",
    ]
    if max_n < 2:
        kinds.remove("k_greater_than_n")
    kind = random.choice(kinds)

    if kind == "k_zero":
        n = random.randint(1, max_n)
        return n, 0
    if kind == "k_equals_n":
        n = random.randint(1, max_n)
        return n, n
    if kind == "k_equals_twice_n":
        n = random.randint(1, min(max_n, 10))
        return n, 2 * n
    if kind == "k_greater_than_n":
        n = random.randint(2, max_n)
        options = [k for k in range(n + 1, 21) if k % n != 0]
        return n, random.choice(options)
    if kind == "k_equals_n_minus_one":
        n = random.randint(1, max_n)
        return n, n - 1
    if kind == "k_one":
        n = random.randint(1, max_n)
        return n, 1
    return 1, random.randint(0, 20)


def generate(max_n: int = 10, max_val: int = 10**9) -> str:
    """Generate an array and left-rotation count with deliberate edge cases."""
    if max_n < 1:
        raise ValueError("max_n must be at least 1")
    if max_val < 0:
        raise ValueError("max_val must be non-negative")
    max_n = min(max_n, 10)

    if random.random() < 0.40:
        n, k = _edge_case(max_n)
    else:
        n = random.randint(1, max_n)
        k = random.randint(0, 20)

    values = [random.randint(-max_val, max_val) for _ in range(n)]
    return f"{n} {k}\n{' '.join(map(str, values))}\n"
