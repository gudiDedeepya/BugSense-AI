# NAME: 1 <= n, m <= 5, |a_ij| <= 1000000000. Input: n m, then n rows of m ints.
import random


_LIMIT = 1_000_000_000


def _dimensions(max_n: int) -> tuple[int, int]:
    """Choose unequal dimensions whenever the bound permits."""
    bound = max(1, min(5, max_n))
    pairs = [(n, m) for n in range(1, bound + 1) for m in range(1, bound + 1) if n != m]
    if not pairs:
        return 1, 1
    return random.choice(pairs)


def _random_grid(n: int, m: int) -> list[list[int]]:
    """Create a grid with at least 40 percent values at the limits."""
    total = n * m
    extreme_count = (2 * total + 4) // 5
    extreme_positions = set(random.sample(range(total), extreme_count))
    values = []
    for index in range(total):
        if index in extreme_positions:
            values.append(random.choice([-_LIMIT, _LIMIT]))
        else:
            values.append(random.randint(-_LIMIT + 1, _LIMIT - 1))
    return [values[i * m:(i + 1) * m] for i in range(n)]


def _single_row(max_n: int) -> tuple[int, int, list[list[int]]]:
    """Generate an input with one row."""
    bound = max(1, min(5, max_n))
    m = random.randint(2, bound) if bound >= 2 else 1
    return 1, m, [_random_grid(1, m)[0]]


def _single_column(max_n: int) -> tuple[int, int, list[list[int]]]:
    """Generate an input with one column."""
    bound = max(1, min(5, max_n))
    n = random.randint(2, bound) if bound >= 2 else 1
    return n, 1, [[row[0]] for row in _random_grid(n, 1)]


def _square(max_n: int) -> tuple[int, int, list[list[int]]]:
    """Generate a square grid."""
    bound = max(1, min(5, max_n))
    n = random.randint(1, bound)
    return n, n, _random_grid(n, n)


def _positive_row(max_n: int) -> tuple[int, int, list[list[int]]]:
    """Include a whole row of maximum positive values."""
    n, m = _dimensions(max_n)
    grid = _random_grid(n, m)
    row = random.randint(0, n - 1)
    grid[row] = [_LIMIT] * m
    return n, m, grid


def _negative_rows(max_n: int) -> tuple[int, int, list[list[int]]]:
    """Make every row entirely negative and include extreme values."""
    n, m = _dimensions(max_n)
    return n, m, [[-_LIMIT] * m for _ in range(n)]


def _best_first(max_n: int) -> tuple[int, int, list[list[int]]]:
    """Make the first row the unique maximum-sum row."""
    n, m = _dimensions(max_n)
    grid = [[-_LIMIT] * m for _ in range(n)]
    grid[0] = [_LIMIT] * m
    return n, m, grid


def _best_last(max_n: int) -> tuple[int, int, list[list[int]]]:
    """Make the last row the unique maximum-sum row."""
    n, m = _dimensions(max_n)
    grid = [[-_LIMIT] * m for _ in range(n)]
    grid[n - 1] = [_LIMIT] * m
    return n, m, grid


def _random_case(max_n: int) -> tuple[int, int, list[list[int]]]:
    """Generate a random rectangular grid."""
    n, m = _dimensions(max_n)
    return n, m, _random_grid(n, m)


def _format_input(n: int, m: int, grid: list[list[int]]) -> str:
    """Serialize a grid in the required input format."""
    lines = [f"{n} {m}"]
    lines.extend(" ".join(map(str, row)) for row in grid)
    return "\n".join(lines) + "\n"


def generate(max_n: int = 10) -> str:
    """Generate a valid grid-row-maximum input ending in a newline."""
    max_n = max(1, min(max_n, 5))
    if random.random() < 0.25:
        edge_case = random.choice(
            [
                _single_row,
                _single_column,
                _square,
                _positive_row,
                _negative_rows,
                _best_first,
                _best_last,
            ]
        )
        n, m, grid = edge_case(max_n)
    else:
        n, m, grid = _random_case(max_n)
    return _format_input(n, m, grid)
