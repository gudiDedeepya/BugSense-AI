# NAME: 2 <= n <= 10, |a_i| <= 1e9. Input: n, then n ints.
import random


_LIMIT = 1_000_000_000


def _two_elements(max_n: int) -> list[int]:
    """Return the smallest valid input size with both values extreme."""
    return [-_LIMIT, -_LIMIT]


def _two_large_negatives(max_n: int) -> list[int]:
    """Make two large negative values produce the maximum product."""
    return [-_LIMIT, -_LIMIT] + [1] * (random.randint(2, max_n) - 2)


def _one_negative_rest_positive(max_n: int) -> list[int]:
    """Combine one extreme negative value with positive extremes."""
    n = random.randint(2, max_n)
    return [-_LIMIT] + [_LIMIT] * (n - 1)


def _zeros_mixed_in(max_n: int) -> list[int]:
    """Mix zero with positive and negative extreme values."""
    n = random.randint(2, max_n)
    values = [0]
    for i in range(1, n):
        values.append(_LIMIT if i % 2 == 1 else -_LIMIT)
    return values


def _all_equal(max_n: int) -> list[int]:
    """Return equal values at an allowed magnitude limit."""
    n = random.randint(2, max_n)
    value = random.choice([-_LIMIT, _LIMIT])
    return [value] * n


def _alternating_limits(max_n: int) -> list[int]:
    """Return values alternating between both allowed extremes."""
    n = random.randint(2, max_n)
    return [_LIMIT if i % 2 == 0 else -_LIMIT for i in range(n)]


def _random_case(max_n: int) -> list[int]:
    """Generate a mixed case with at least 40 percent extreme values."""
    n = random.randint(2, max_n)
    extreme_count = (2 * n + 4) // 5
    extreme_positions = set(random.sample(range(n), extreme_count))
    values = []
    for i in range(n):
        if i in extreme_positions:
            values.append(random.choice([-_LIMIT, _LIMIT]))
        else:
            values.append(random.randint(-_LIMIT + 1, _LIMIT - 1))
    return values


def generate(max_n: int = 10) -> str:
    """Generate one valid max-pair-product input ending with a newline."""
    max_n = max(2, min(max_n, 10))
    if random.random() < 0.25:
        edge_case = random.choice(
            [
                _two_elements,
                _two_large_negatives,
                _one_negative_rest_positive,
                _zeros_mixed_in,
                _all_equal,
                _alternating_limits,
            ]
        )
        values = edge_case(max_n)
    else:
        values = _random_case(max_n)
    return f"{len(values)}\n{' '.join(map(str, values))}\n"
