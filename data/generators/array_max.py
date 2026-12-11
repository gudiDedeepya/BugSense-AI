# array_max: 1 <= n <= 10, -10^9 <= a_i <= 10^9.
# Input: n on the first line, then n integers on the second line.
# Assumes max_n >= 2.

import random


def _random_values(n, max_val):
    return [random.randint(-max_val, max_val) for _ in range(n)]


def _edge_case(max_n, max_val):
    kind = random.choice([
        "n_is_one", "all_equal", "all_negative", "max_first",
        "max_last", "increasing", "decreasing", "tied_max",
    ])
    n = 1 if kind == "n_is_one" else random.randint(2, max_n)

    if kind == "n_is_one":
        return _random_values(1, max_val)

    if kind == "all_equal":
        return [random.randint(-max_val, max_val)] * n

    if kind == "all_negative":
        return [random.randint(-max_val, -1) for _ in range(n)]

    if kind in ("max_first", "max_last"):
        arr = _random_values(n, max_val)
        i = arr.index(max(arr))
        target = 0 if kind == "max_first" else n - 1
        arr[i], arr[target] = arr[target], arr[i]
        return arr

    if kind in ("increasing", "decreasing"):
        arr = sorted(random.sample(range(-max_val, max_val + 1), n))
        return arr if kind == "increasing" else arr[::-1]

    # tied_max: the maximum value appears at two different positions
    arr = _random_values(n, max_val)
    m = max(arr)
    for p in random.sample(range(n), 2):
        arr[p] = m
    return arr


def generate(max_n=10, max_val=10**9):
    if random.random() < 0.25:
        arr = _edge_case(max_n, max_val)
    else:
        n = random.randint(1, max_n)
        arr = _random_values(n, max_val)
    return f"{len(arr)}\n{' '.join(map(str, arr))}\n"