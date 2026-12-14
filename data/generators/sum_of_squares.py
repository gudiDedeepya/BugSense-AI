# NAME: 1 <= n <= 10, |a_i| <= 100000. Input: n, then n ints.
import random


def _single_element(max_n: int) -> list[int]:
    """Return a single-element case."""
    return [random.choice([-100_000, 0, 100_000])]


def _all_zeros(max_n: int) -> list[int]:
    """Return an all-zero case."""
    return [0] * random.randint(1, max_n)


def _all_limits(max_n: int) -> list[int]:
    """Return values all equal to one of the limits."""
    value = random.choice([-100_000, 100_000])
    return [value] * random.randint(1, max_n)


def _one_extreme(max_n: int) -> list[int]:
    """Return one limit value among small values."""
    n = random.randint(1, max_n)
    values = [random.randint(-10, 10) for _ in range(n)]
    values[random.randrange(n)] = random.choice([-100_000, 100_000])
    return values


def _mixed_limits(max_n: int) -> list[int]:
    """Return a case containing both signed limits when possible."""
    n = random.randint(1, max_n)
    values = [random.choice([-100_000, 100_000]) for _ in range(n)]
    if n >= 2:
        values[0] = 100_000
        values[1] = -100_000
    return values


def _random_case(max_n: int) -> list[int]:
    """Generate a random case with at least 40 percent limit values."""
    n = random.randint(1, max_n)
    extreme_count = (2 * n + 4) // 5
    extreme_positions = set(random.sample(range(n), extreme_count))
    values = []
    for i in range(n):
        if i in extreme_positions:
            values.append(random.choice([-100_000, 100_000]))
        else:
            values.append(random.randint(-99_999, 99_999))
    return values


def generate(max_n: int = 10) -> str:
    """Generate one valid sum-of-squares input."""
    max_n = max(1, min(max_n, 10))
    if random.random() < 0.25:
        edge_case = random.choice(
            [_single_element, _all_zeros, _all_limits, _one_extreme, _mixed_limits]
        )
        values = edge_case(max_n)
    else:
        values = _random_case(max_n)
    return f"{len(values)}\n{' '.join(map(str, values))}\n"
