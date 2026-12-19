import pandas as pd
import pytest

from src.train_localizer import (
    apply_extra_pair_guards,
    extra_pairs_to_examples_frame,
    mix_training_frames,
    prepare_line_examples,
)


def _code(value: str) -> str:
    return (
        "#include <bits/stdc++.h>\n"
        "using namespace std;\n"
        "int main() {\n"
        f"  int value = {value};\n"
        "  cout << value << '\\n';\n"
        "  return 0;\n"
        "}\n"
    )


def test_extra_guards_drop_synthetic_split_ids_and_real_code_similarity() -> None:
    real_code = _code("999")
    extra = pd.DataFrame(
        [
            {
                "problem_id": "p01234",
                "split": "train",
                "fail_code": _code("1"),
                "pass_code": _code("2"),
                "target_lines": "4",
            },
            {
                "problem_id": "p05000",
                "split": "train",
                "fail_code": real_code,
                "pass_code": _code("998"),
                "target_lines": "4",
            },
            {
                "problem_id": "p06000",
                "split": "train",
                "fail_code": _code("30"),
                "pass_code": _code("31"),
                "target_lines": "4",
            },
        ]
    )
    real_test = pd.DataFrame(
        [
            {
                "problem_id": "p07000",
                "fail_code": real_code,
                "pass_code": _code("997"),
            }
        ]
    )

    guarded, counts = apply_extra_pair_guards(
        extra,
        {"train": [], "val": ["cc_p01234-title"], "test": []},
        real_test,
    )

    assert guarded["problem_id"].tolist() == ["p06000"]
    assert counts == {
        "input": 3,
        "synthetic_val_test": 1,
        "real_code_tfidf": 1,
        "real_problem_id_remaining": 0,
        "remaining": 1,
    }


def test_extra_guards_assert_when_a_real_test_problem_id_remains() -> None:
    extra = pd.DataFrame(
        [
            {
                "problem_id": "cc_p07000-title",
                "split": "train",
                "fail_code": _code("123456"),
                "pass_code": _code("654321"),
                "target_lines": "4",
            }
        ]
    )
    real_test = pd.DataFrame(
        [
            {
                "problem_id": "p07000",
                "fail_code": _code("1"),
                "pass_code": _code("2"),
            }
        ]
    )

    with pytest.raises(AssertionError, match="real-test problem_id"):
        apply_extra_pair_guards(extra, {"val": [], "test": []}, real_test)


def test_extra_pair_frame_parses_all_target_lines() -> None:
    adapted = extra_pairs_to_examples_frame(
        pd.DataFrame(
            [
                {
                    "problem_id": "cc_p01234-title",
                    "split": "train",
                    "fail_code": _code("1"),
                    "pass_code": _code("2"),
                    "target_lines": "4;5",
                }
            ]
        )
    )

    assert adapted.loc[0, "problem_id"] == "p01234"
    assert adapted.loc[0, "code"] == _code("1")
    assert adapted.loc[0, "targets"] == [4, 5]


def test_mixing_repeats_extra_pairs_or_uses_real_only() -> None:
    synthetic = pd.DataFrame({"id": ["syn-1", "syn-2"]})
    extra = pd.DataFrame({"id": ["extra-1", "extra-2"]})

    mixed = mix_training_frames(synthetic, extra, extra_repeat=3)
    real_only = mix_training_frames(
        synthetic,
        extra,
        real_only=True,
        extra_repeat=2,
    )

    assert mixed["id"].tolist() == [
        "syn-1",
        "syn-2",
        "extra-1",
        "extra-2",
        "extra-1",
        "extra-2",
        "extra-1",
        "extra-2",
    ]
    assert real_only["id"].tolist() == [
        "extra-1",
        "extra-2",
        "extra-1",
        "extra-2",
    ]


def test_mixed_target_columns_keep_synthetic_and_multi_line_targets() -> None:
    class CharacterTokenizer:
        def __call__(self, code: str, **_kwargs: object) -> dict[str, list]:
            offsets = [(0, 0)] + [
                (index, index + 1) for index in range(len(code))
            ] + [(0, 0)]
            return {
                "input_ids": list(range(len(offsets))),
                "offset_mapping": offsets,
            }

    frame = pd.DataFrame(
        [
            {
                "id": "synthetic",
                "split": "train",
                "category": "off_by_one",
                "code": "int a;\nint b;\n",
                "line": 2,
                "targets": float("nan"),
            },
            {
                "id": "bugnet",
                "split": "train",
                "category": "bugnet",
                "code": "int a;\nint b;\n",
                "line": float("nan"),
                "targets": [1, 2],
            },
        ]
    )

    examples = prepare_line_examples(frame, CharacterTokenizer())

    assert examples[0].target_indices == [1]
    assert examples[1].target_indices == [0, 1]
