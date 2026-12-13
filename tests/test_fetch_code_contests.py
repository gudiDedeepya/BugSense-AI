from src.external.fetch_code_contests import same_output


def test_same_output_ignores_trailing_whitespace() -> None:
    assert same_output("answer\n \t", "answer")
    assert same_output("answer", "answer\n")


def test_same_output_preserves_internal_whitespace() -> None:
    assert not same_output("an swer\n", "answer\n")
