# NAME: 2 <= n <= 10, 0 <= a_i <= 1500000000, 0 <= target <= 3000000000. Input: n target, then n ints.
import random


_LIMIT = 1_500_000_000
_NEAR_WIDTH = 1_000_000
_MAX_TARGET = 3_000_000_000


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


def _pair_target(values: list[int]) -> int:
    """Choose a valid target equal or adjacent to a real pair sum."""
    pair_sum = values[0] + values[1]
    deltas = [
        delta
        for delta in (-1, 0, 1)
        if 0 <= pair_sum + delta <= _MAX_TARGET
    ]
    return pair_sum + random.choice(deltas)


def _yes_pair(max_n: int) -> tuple[list[int], int]:
    """Pick two upper-limit values and set target near their sum."""
    n = random.randint(2, max_n)
    values = _values(n, minimum_near_limit=2)
    return values, _pair_target(values)


def _no_duplicate_double(max_n: int) -> tuple[list[int], int]:
    """Double one unique maximum while keeping all other pairs below it."""
    n = random.randint(2, max_n)
    values = [_LIMIT]
    values.extend(
        random.randint(_LIMIT - _NEAR_WIDTH, _LIMIT - 1)
        for _ in range(max((2 * (n - 1) + 4) // 5, 1))
    )
    values = values[:n]
    values.extend([0] * (n - len(values)))
    return values, 2 * _LIMIT


def _duplicates(max_n: int) -> tuple[list[int], int]:
    """Include duplicate values that form the target pair."""
    n = random.randint(2, max_n)
    repeated = random.randint(_LIMIT - _NEAR_WIDTH, _LIMIT)
    values = [repeated, repeated]
    values.extend(_values(n - 2))
    return values, 2 * repeated


def _both_large(max_n: int) -> tuple[list[int], int]:
    """Use two maximum values and their maximum possible sum."""
    return [_LIMIT, _LIMIT], _MAX_TARGET


def _two_elements(max_n: int) -> tuple[list[int], int]:
    """Generate an arbitrary two-element case."""
    values = _values(2, minimum_near_limit=2)
    return values, _pair_target(values)


def _random_case(max_n: int) -> tuple[list[int], int]:
    """Generate limit-heavy values and a target near a real pair sum."""
    n = random.randint(2, max_n)
    values = _values(n, minimum_near_limit=2)
    return values, _pair_target(values)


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
