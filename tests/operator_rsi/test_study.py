import pytest

from open_science.core.contracts import Patch
from open_science.core.files import save
from open_science.operator_rsi.study import conduct, design


def example():
    return dict(
        operator="Exp",
        source="src",
        family="elementwise",
        question="test",
        cases=[
            dict(case_id=i, dtype=["float32"], attrs={"factor": i}, input_shape=[[i]])
            for i in range(1, 21)
        ],
    )


def test_split():
    (task,) = design([example()])
    for ids in task["targets"].values():
        assert not set(ids).intersection(task["holdout"] + task["selection"])
    assert task["targets"]["coverage"][0] == 12
    with pytest.raises(ValueError):
        design([example()], select=(1,))


def test_campaign(tmp_path):
    checks = []

    def launch(root, op, case, patch):
        if patch is None:
            candidate = Patch(repo_ref="test", base_digest="a", diff=str(case))
            save(root / "best.json", candidate.model_dump(mode="json"))
        elif "holdout" in root.name:
            checks.append(patch.diff)
        child = 11 if case == 19 else 8
        return dict(
            operator=op,
            case=case,
            mode="real",
            reason="verification_complete" if patch else "no_strategy",
            history=[dict(measurement_id=str(case), elapsed_us=x) for x in (10, child)],
            cost=dict(tokens=0, llm_calls=0, eval_units=2),
        )

    results = conduct(tmp_path, design([example()]), launch)
    assert checks == ["4"] * 4 + ["12"] * 4
    assert results["coverage"]["regressions"] == 1
    assert results["ordered"]["geometric_speedup"] == pytest.approx(
        ((10 / 8) ** 3 * (10 / 11)) ** 0.25
    )


def test_failed_pair(tmp_path):
    def fail(*args):
        raise RuntimeError("device")

    totals = conduct(tmp_path, design([example()]), fail)
    assert totals["ordered"]["geometric_speedup"] is None
