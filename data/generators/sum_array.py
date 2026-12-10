import random


def generate(max_n=10, max_val=10**9):
    n = random.randint(1, max_n)
    arr = [random.randint(1, max_val) for _ in range(n)]
    return f"{n}\n{' '.join(map(str, arr))}\n"