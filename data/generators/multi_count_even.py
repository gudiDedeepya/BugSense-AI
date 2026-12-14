# NAME: 1 <= T <= 5, 1 <= n <= 8, |a_i| <= 100. Input: T, then T cases of n followed by n ints.
import random


_LIMIT = 100


def _random_values(n: int) -> list[int]:
    """Generate values with at least 40 percent at the numeric limits."""
    extreme_count = (2 * n + 4) // 5
    extreme_positions = set(random.sample(range(n), extreme_count))
    values = []
    for i in range(n):
        if i in extreme_positions:
            values.append(random.choice([-_LIMIT, _LIMIT]))
        else:
            values.append(random.randint(-_LIMIT + 1, _LIMIT - 1))
    return values


def _random_case() -> list[int]:
    """Create one random test case."""
    n = random.randint(1, 8)
    return _random_values(n)


def _t_one(max_n: int) -> list[list[int]]:
    """Return one test case."""
    return [_random_case()]


def _t_five(max_n: int) -> list[list[int]]:
    """Return the maximum number of test cases."""
    return [_random_case() for _ in range(5)]


def _n_one(max_n: int) -> list[list[int]]:
    """Include a test case containing a single value."""
    cases = [_random_values(1)]
    cases.extend(_random_case() for _ in range(random.randint(0, 4)))
    return cases


def _all_even(max_n: int) -> list[list[int]]:
    """Make every value even, including limit values."""
    return [
        [random.choice([-_LIMIT, _LIMIT]) for _ in range(random.randint(1, 8))]
        for _ in range(random.randint(1, 5))
    ]


def _all_odd(max_n: int) -> list[list[int]]:
    """Make every value odd and close to a numeric limit."""
    return [
        [random.choice([-_LIMIT + 1, _LIMIT - 1]) for _ in range(random.randint(1, 8))]
        for _ in range(random.randint(1, 5))
    ]


def _reset_trap(max_n: int) -> list[list[int]]:
    """Put many evens before an all-odd case to expose a missing reset."""
    cases = [[_LIMIT] * 8, [-_LIMIT + 1] * 8]
    case_count = random.randint(2, 5)
    cases.extend(_random_case() for _ in range(case_count - 2))
    return cases


def _format_input(cases: list[list[int]]) -> str:
    """Serialize test cases using the problem's input format."""
    lines = [str(len(cases))]
    for values in cases:
        lines.append(str(len(values)))
        lines.append(" ".join(map(str, values)))
    return "\n".join(lines) + "\n"


def generate(max_n: int = 10) -> str:
    """Generate a valid multi-case even-count input."""
    if random.random() < 0.25:
        edge_case = random.choice(
            [_t_one, _t_five, _n_one, _all_even, _all_odd, _reset_trap]
        )
        cases = edge_case(max_n)
    elif random.random() < 0.65:
        cases = _reset_trap(max_n)
    else:
        cases = [_random_case() for _ in range(random.randint(1, 5))]
    return _format_input(cases)
