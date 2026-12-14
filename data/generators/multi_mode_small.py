# NAME: 1 <= T <= 5, 1 <= n <= 8, 1 <= a_i <= 5. Input: T, then T cases of n followed by n ints.
import random


_MIN_VALUE = 1
_MAX_VALUE = 5


def _random_values(n: int) -> list[int]:
    """Generate values with at least 40 percent at the limits."""
    extreme_count = (2 * n + 4) // 5
    extreme_positions = set(random.sample(range(n), extreme_count))
    values = []
    for i in range(n):
        if i in extreme_positions:
            values.append(random.choice([_MIN_VALUE, _MAX_VALUE]))
        else:
            values.append(random.randint(_MIN_VALUE + 1, _MAX_VALUE - 1))
    return values


def _random_case(max_n: int) -> list[int]:
    """Create one random case within the input constraints."""
    n = random.randint(1, min(8, max_n))
    return _random_values(n)


def _ties(max_n: int) -> list[list[int]]:
    """Create a single case with a tied mode; the smaller value wins."""
    n = min(8, max_n)
    if n < 2:
        return [[1]]
    if n % 2 == 1:
        n -= 1
    left_count = n // 2
    return [[1] * left_count + [5] * (n - left_count)]


def _all_equal(max_n: int) -> list[list[int]]:
    """Create cases where each case has one repeated value."""
    case_count = random.randint(1, 5)
    return [
        [random.choice([1, 5])] * random.randint(1, min(8, max_n))
        for _ in range(case_count)
    ]


def _single_value(max_n: int) -> list[list[int]]:
    """Create a single-element case."""
    cases = [[random.choice([1, 5])]]
    if max_n >= 1:
        cases.extend(_random_case(max_n) for _ in range(random.randint(0, 4)))
    return cases


def _different_modes(max_n: int) -> list[list[int]]:
    """Ensure the first two cases have different modes."""
    n = min(8, max_n)
    majority_count = n // 2 + 1
    minority_count = n - majority_count
    first = [1] * majority_count + [5] * minority_count
    second = [5] * majority_count + [1] * minority_count
    cases = [first, second]
    cases.extend(_random_case(max_n) for _ in range(random.randint(0, 3)))
    return cases


def _format_input(cases: list[list[int]]) -> str:
    """Serialize cases in the required input format."""
    lines = [str(len(cases))]
    for values in cases:
        lines.append(str(len(values)))
        lines.append(" ".join(map(str, values)))
    return "\n".join(lines) + "\n"


def generate(max_n: int = 10) -> str:
    """Generate a valid multi-case mode input."""
    if random.random() < 0.25:
        cases = random.choice([_ties, _all_equal, _single_value])(max_n)
    elif random.random() < 2 / 3:
        cases = _different_modes(max_n)
    else:
        cases = [_random_case(max_n) for _ in range(random.randint(1, 5))]
    return _format_input(cases)
