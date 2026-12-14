from src.baselines.line_baseline import extract_changed_lines


def test_extract_changed_lines_for_replace_delete_and_insert() -> None:
    assert extract_changed_lines("first\nbuggy\nlast", "first\ncorrect\nlast") == [
        (2, "buggy")
    ]
    assert extract_changed_lines("first\nextra\nlast", "first\nlast") == [
        (2, "extra")
    ]
    assert extract_changed_lines("first\nlast", "first\ninserted\nlast") == [
        (1, "first")
    ]
