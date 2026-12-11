# Constraints: 1 <= length <= 10; characters are a, b, or c. Input: one string line.

import random


_ALPHABET = "abc"


def _random_palindrome(max_n: int) -> str:
    """Build a palindrome by mirroring a random first half."""
    length = random.randint(1, max_n)
    half_length = (length + 1) // 2
    half = "".join(random.choice(_ALPHABET) for _ in range(half_length))
    if length % 2:
        return half + half[:-1][::-1]
    return half + half[::-1]


def _near_palindrome(max_n: int) -> str:
    """Change one random character of a generated palindrome."""
    characters = list(_random_palindrome(max_n))
    index = random.randrange(len(characters))
    replacements = [
        character
        for character in _ALPHABET
        if character != characters[index]
    ]
    characters[index] = random.choice(replacements)
    return "".join(characters)


def generate(max_n: int = 10) -> str:
    """Generate a palindrome, near-palindrome, or fully random string."""
    if max_n < 1:
        raise ValueError("max_n must be at least 1")
    max_n = min(max_n, 10)

    choice = random.random()
    if choice < 0.40:
        value = _random_palindrome(max_n)
    elif choice < 0.70:
        value = _near_palindrome(max_n)
    else:
        length = random.randint(1, max_n)
        value = "".join(
            random.choice(_ALPHABET) for _ in range(length)
        )

    return value + "\n"
