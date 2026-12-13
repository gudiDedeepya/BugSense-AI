from src.external.nearest import diff_size, tokenize_cpp


def test_diff_size_counts_replaced_tokens() -> None:
    old_tokens = ["int", "value", "=", "1", ";"]
    new_tokens = ["int", "result", "=", "2", ";"]

    assert diff_size(old_tokens, new_tokens) == 2


def test_tokenizer_skips_comments_and_tracks_lines() -> None:
    source = "int x; // ignored\n/* ignored\nstill ignored */\nx++;\n"

    assert tokenize_cpp(source) == [
        ("int", 1),
        ("x", 1),
        (";", 1),
        ("x", 4),
        ("++", 4),
        (";", 4),
    ]
