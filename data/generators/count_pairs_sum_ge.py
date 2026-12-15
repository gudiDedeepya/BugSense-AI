# NAME: 1 <= n <= 10, 0 <= k <= 3000000000, 0 <= a_i <= 1500000000. Input: n k, then n ints.
import random


_LIMIT = 1_500_000_000
_NEAR_WIDTH = 1_000_000
_MAX_K = 3_000_000_000


def _values(n: int, minimum_near_limit: int = 0) -> list[int]:
    """Make at least 40 percent of values close to the upper limit."""
    near_count = max((2 * n + 4) // 5, minimum_near_limit)
    values = [
        random.randint(_LIMIT - _NEAR_WIDTH, _LIMIT)
        for _ in range(near_count)
    ]
    values.extend(
        random.randint(0, _LIMIT - _NEAR_WIDTH - 1)
        for _ in range(n - near_count)
    )
    return values


def _pair_threshold(values: list[int]) -> int:
    """Choose a near-pair-sum threshold from two upper-limit values."""
    pair_sum = values[0] + values[1]
    deltas = [
        delta
        for delta in (-1, 0, 1)
        if 0 <= pair_sum + delta <= _MAX_K
    ]
    return pair_sum + random.choice(deltas)


def _single_element(max_n: int) -> tuple[list[int], int]:
    """Return a one-element input with a value near the upper limit."""
    return [_values(1)[0]], random.randint(0, _MAX_K)


def _zero_threshold(max_n: int) -> tuple[list[int], int]:
    """Return a case where every possible pair meets k=0."""
    n = random.randint(1, max_n)
    return _values(n), 0


def _maximum_threshold(max_n: int) -> tuple[list[int], int]:
    """Use the largest valid threshold and maximal values."""
    n = random.randint(1, max_n)
    return [_LIMIT] * n, _MAX_K


def _all_maximum_values(max_n: int) -> tuple[list[int], int]:
    """Use only the largest allowed array value."""
    n = random.randint(1, max_n)
    return [_LIMIT] * n, random.randint(0, _MAX_K)


def _pair_sum_threshold(max_n: int) -> tuple[list[int], int]:
    """Set k to a real pair sum or an adjacent value when possible."""
    n = random.randint(2, max_n)
    values = _values(n, minimum_near_limit=2)
    return values, _pair_threshold(values)


def _mixed_extremes(max_n: int) -> tuple[list[int], int]:
    """Mix upper-limit values with zeros while retaining enough high values."""
    n = random.randint(1, max_n)
    near_count = (2 * n + 4) // 5
    values = [_LIMIT] * near_count + [0] * (n - near_count)
    return values, random.randint(0, _MAX_K)


def _random_case(max_n: int) -> tuple[list[int], int]:
    """Generate limit-heavy values and a threshold near a real pair sum."""
    n = random.randint(1, max_n)
    if n == 1:
        return _values(n), random.randint(0, _MAX_K)
    values = _values(n, minimum_near_limit=2)
    return values, _pair_threshold(values)


def generate(max_n: int = 10) -> str:
    """Generate one valid pair-counting input ending in a newline."""
    max_n = max(1, min(max_n, 10))
    if random.random() < 0.25:
        edge_case = random.choice(
            [
                _single_element,
                _zero_threshold,
                _maximum_threshold,
                _all_maximum_values,
                _pair_sum_threshold,
                _mixed_extremes,
            ]
        )
        values, k = edge_case(max_n)
    else:
        values, k = _random_case(max_n)
    return f"{len(values)} {k}\n{' '.join(map(str, values))}\n"
