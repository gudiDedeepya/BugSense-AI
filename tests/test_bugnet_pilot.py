from src.external.bugnet_pilot import extract_changed_lines


def test_extract_changed_lines_from_made_up_bugnet_row() -> None:
    row = {
        "fail": "first\nold_value\nlast\n",
        "pass": "first\nnew_value\nlast\n",
        "i1": 1,
        "i2": 2,
        "j1": 1,
        "j2": 2,
    }

    assert extract_changed_lines(row) == ("old_value", "new_value")


def test_extract_changed_lines_handles_insert_span() -> None:
    row = {
        "fail": "first\nlast\n",
        "pass": "first\ninserted\nlast\n",
        "i1": 1,
        "i2": 1,
        "j1": 1,
        "j2": 2,
    }

    assert extract_changed_lines(row) == ("", "inserted")
