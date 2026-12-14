# NAME: 2 <= n <= 10, 0 <= a_i <= 1000000000, 0 <= target <= 2000000000. Input: n target, then n ints.
import random


_LIMIT = 1_000_000_000
_MAX_TARGET = 2_000_000_000


def _limit_heavy_values(n: int) -> list[int]:
    """Create values with at least 40 percent at a valid limit."""
    extreme_count = (2 * n + 4) // 5
    extreme_positions = set(random.sample(range(n), extreme_count))
    values = []
    for i in range(n):
        if i in extreme_positions:
            values.append(random.choice([0, _LIMIT]))
        else:
            values.append(random.randint(1, _LIMIT - 1))
    return values


def _yes_pair(max_n: int) -> tuple[list[int], int]:
    """Pick two distinct positions and set target to their sum."""
    n = random.randint(2, max_n)
    values = _limit_heavy_values(n)
    first, second = random.sample(range(n), 2)
    return values, values[first] + values[second]


def _no_duplicate_double(max_n: int) -> tuple[list[int], int]:
    """Double a unique maximum while keeping every other pair below it."""
    n = random.randint(2, max_n)
    values = [_LIMIT]
    values.extend(random.randint(1, 400_000_000) for _ in range(n - 1))
    return values, 2 * _LIMIT


def _duplicates(max_n: int) -> tuple[list[int], int]:
    """Include duplicate values that form the target pair."""
    n = random.randint(2, max_n)
    repeated = random.choice([0, _LIMIT])
    values = [repeated, repeated]
    values.extend(random.choice([0, _LIMIT]) for _ in range(n - 2))
    return values, 2 * repeated


def _both_large(max_n: int) -> tuple[list[int], int]:
    """Use two maximum values and their maximum possible sum."""
    return [_LIMIT, _LIMIT], _MAX_TARGET


def _two_elements(max_n: int) -> tuple[list[int], int]:
    """Generate an arbitrary two-element case."""
    values = _limit_heavy_values(2)
    return values, random.randint(0, _MAX_TARGET)


def _random_case(max_n: int) -> tuple[list[int], int]:
    """Generate an unconstrained target with limit-heavy values."""
    n = random.randint(2, max_n)
    return _limit_heavy_values(n), random.randint(0, _MAX_TARGET)


def generate(max_n: int = 10) -> str:
    """Generate a valid two-sum existence input ending in a newline."""
    max_n = max(2, min(max_n, 10))
    if random.random() < 0.25:
        values, target = random.choice(
            [_yes_pair, _no_duplicate_double, _duplicates, _both_large, _two_elements]
        )(max_n)
    elif random.random() < 2 / 3:
        values, target = _yes_pair(max_n)
    else:
        values, target = _random_case(max_n)
    return f"{len(values)} {target}\n{' '.join(map(str, values))}\n"
