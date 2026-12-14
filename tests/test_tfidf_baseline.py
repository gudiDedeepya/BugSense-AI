import pandas as pd

from src.baselines.tfidf_baseline import run_pipeline


def test_baseline_pipeline_runs_on_thirty_made_up_rows() -> None:
    categories = ["off_by_one", "array_indexing", "incorrect_operator"]
    rows = []
    for index in range(30):
        split = "train" if index < 18 else "val" if index < 24 else "test"
        parent = "" if index % 2 == 0 else "prgbench-parent"
        category = categories[index % len(categories)]
        rows.append(
            {
                "problem_id": f"p{index % 5}",
                "parent": parent,
                "category": category,
                "code": (
                    "#include <bits/stdc++.h>\n"
                    f"int main() {{ int value = {index % 4}; "
                    f"cout << value << {index % 3}; }}"
                ),
                "split": split,
            }
        )
    training = pd.DataFrame(rows)
    real_test = pd.DataFrame(
        [
            {
                "fail_code": f"int main() {{ int value = {index % 4}; cout << value; }}",
                "label": categories[index % len(categories)],
                "reportable_class": True,
            }
            for index in range(6)
        ]
    )

    report = run_pipeline(training, real_test)

    assert "Configuration A — synthetic only" in report
    assert "Configuration B — synthetic + prgbench" in report
    assert "Character TF-IDF + LogisticRegression" in report
    assert "Majority-class baseline" in report
    assert "Validation" in report
    assert "In-distribution test" in report
    assert "Real test" in report
    assert "incorrect_operator" not in report
    assert "wrong_operator" in report
    assert "95% bootstrap CI" in report
    assert "Confusion matrix" in report
