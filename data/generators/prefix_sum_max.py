# NAME: 1 <= n <= 10, |a_i| <= 1e9. Input: n, then n ints.
import random


def _single_element(max_n: int) -> list[int]:
    """Return a one-element boundary case."""
    return [1_000_000_000]


def _all_positive(max_n: int) -> list[int]:
    """Return the largest allowed positive values."""
    return [1_000_000_000] * min(max_n, 10)


def _all_negative(max_n: int) -> list[int]:
    """Return an all-negative case."""
    return [-1_000_000_000] * random.randint(1, min(max_n, 10))


def _maximum_at_start(max_n: int) -> list[int]:
    """Make the first prefix strictly larger than later prefixes."""
    n = min(max_n, 10)
    return [1_000_000_000] + [-1_000_000_000] * (n - 1)


def _maximum_at_end(max_n: int) -> list[int]:
    """Make the final prefix the unique maximum when possible."""
    n = min(max_n, 10)
    if n == 1:
        return [1_000_000_000]
    return [-1_000_000_000] * (n - 1) + [1_000_000_000]


def _alternating(max_n: int) -> list[int]:
    """Return alternating extreme values."""
    n = random.randint(1, min(max_n, 10))
    return [1_000_000_000 if i % 2 == 0 else -1_000_000_000 for i in range(n)]


def _random_case(max_n: int) -> list[int]:
    """Generate a mixed case with at least 40 percent extreme values."""
    n = random.randint(1, min(max_n, 10))
    extreme_count = (2 * n + 4) // 5
    extreme_positions = set(random.sample(range(n), extreme_count))
    values = []
    for i in range(n):
        if i in extreme_positions:
            values.append(random.choice([-1_000_000_000, 1_000_000_000]))
        else:
            values.append(random.randint(-999_999_999, 999_999_999))
    return values


def generate(max_n: int = 10) -> str:
    """Generate one valid prefix-sum-max input."""
    max_n = max(1, min(max_n, 10))
    if random.random() < 0.25:
        edge_case = random.choice(
            [
                _single_element,
                _all_positive,
                _all_negative,
                _maximum_at_start,
                _maximum_at_end,
                _alternating,
            ]
        )
        values = edge_case(max_n)
    else:
        values = _random_case(max_n)
    return f"{len(values)}\n{' '.join(map(str, values))}\n"
