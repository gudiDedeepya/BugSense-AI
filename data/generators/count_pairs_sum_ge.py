# NAME: 1 <= n <= 10, 0 <= k <= 2000000000, 0 <= a_i <= 1e9. Input: n k, then n ints.
import random


_LIMIT = 1_000_000_000
_MAX_K = 2_000_000_000


def _single_element(max_n: int) -> tuple[list[int], int, bool]:
    """Return a one-element input, which has no valid pairs."""
    return [random.choice([0, _LIMIT])], random.randint(0, _MAX_K), True


def _zero_threshold(max_n: int) -> tuple[list[int], int, bool]:
    """Return a case where every possible pair meets k=0."""
    n = random.randint(1, max_n)
    return _extreme_heavy_values(n), 0, True


def _maximum_threshold(max_n: int) -> tuple[list[int], int, bool]:
    """Use the largest valid threshold and maximal values."""
    n = random.randint(1, max_n)
    values = [_LIMIT] * n
    return values, _MAX_K, True


def _all_maximum_values(max_n: int) -> tuple[list[int], int, bool]:
    """Use only the largest allowed array value."""
    n = random.randint(1, max_n)
    return [_LIMIT] * n, random.randint(0, _MAX_K), False


def _pair_sum_threshold(max_n: int) -> tuple[list[int], int, bool]:
    """Set k to a real pair sum or an adjacent value when possible."""
    n = random.randint(2, max_n) if max_n >= 2 else 1
    values = _extreme_heavy_values(n)
    if n < 2:
        return values, random.randint(0, _MAX_K), True
    return values, _threshold_near_pair_sum(values), True


def _mixed_extremes(max_n: int) -> tuple[list[int], int, bool]:
    """Create a limit-heavy mix of zeros and maximum values."""
    n = random.randint(1, max_n)
    values = [0 if i % 2 == 0 else _LIMIT for i in range(n)]
    return values, random.randint(0, _MAX_K), False


def _extreme_heavy_values(n: int) -> list[int]:
    """Create values with at least 40 percent at either valid endpoint."""
    extreme_count = (2 * n + 4) // 5
    extreme_positions = set(random.sample(range(n), extreme_count))
    values = []
    for i in range(n):
        if i in extreme_positions:
            values.append(random.choice([0, _LIMIT]))
        else:
            values.append(random.randint(1, _LIMIT - 1))
    return values


def _threshold_near_pair_sum(values: list[int]) -> int:
    """Choose a valid threshold equal to, or one away from, a pair sum."""
    first, second = random.sample(range(len(values)), 2)
    pair_sum = values[first] + values[second]
    return max(0, min(_MAX_K, pair_sum + random.choice([-1, 0, 1])))


def _random_case(max_n: int) -> tuple[list[int], int, bool]:
    """Generate a random limit-heavy input and optionally a pair threshold."""
    n = random.randint(1, max_n)
    values = _extreme_heavy_values(n)
    if n >= 2 and random.random() < (2.0 / 3.0):
        return values, _threshold_near_pair_sum(values), True
    return values, random.randint(0, _MAX_K), False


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
        values, k, fixed_threshold = edge_case(max_n)
        if not fixed_threshold and len(values) >= 2 and random.random() < (2.0 / 3.0):
            k = _threshold_near_pair_sum(values)
    else:
        values, k, fixed_threshold = _random_case(max_n)
    return f"{len(values)} {k}\n{' '.join(map(str, values))}\n"
