"""Synthetic timings exercise the real host, transactions, gateway and scheduler."""

import base64
import hashlib

import pytest

from open_science.ascendc.evaluator import CSV_NAMES, TIMING
from open_science.cannbench.catalog import problem_for
from open_science.core.contracts import ResourceUsage
from open_science.operator_rsi.controller import run


class Fixture:
    mode = "mock"
    identity = "synthetic-1"
    case = 1
    row = dict(
        provider="fixture",
        revision="synthetic",
        operator="Example",
        family="toy",
        question="check",
        source="toy",
    )

    def __init__(self, root, outcomes):
        self.root, self.outcomes, self.plans = root, outcomes, {}
        starter = root / "starter"
        starter.mkdir(exist_ok=True)
        self.problem, self.seed = problem_for(
            self.row, self.case, starter, self.identity
        )
        self.previous = 10
        self.failure = None
        self.calls = []

    def plan(self, parent, parameters, context):
        self.calls.append(parameters.model_dump())
        token = str(context.round_index)
        self.plans[token] = {
            "parent_id": parent.candidate_id,
            "summary": "fixture",
            "version": parameters.version + 1,
        }
        return dict(
            plan_id=token if context.round_index < len(self.outcomes) else None,
            version=parameters.version,
            kinds=["fixture"],
        ), ResourceUsage()

    def read_plan(self, token):
        return self.plans[token]

    def implement(self, plan, context):
        return self.seed.model_copy(
            update={"diff": "synthetic-" + str(context.round_index)}
        ), ResourceUsage()

    def failure_stage(self, index):
        return self.failure

    def measure(self, patch, context):
        step = context.round_index
        value = 10 if not patch.diff else self.outcomes[step]
        if isinstance(value, str):
            self.failure = value
            return {}, dict(failure=value, detail="test")
        files = dict(
            zip(
                CSV_NAMES, [f"Duration(us)\n{value}\n".encode(), b"api\n"], strict=False
            )
        )
        checksum = hashlib.sha256(
            b"".join(k.encode() + b"/.\0" + v for k, v in files.items()) * 5
        ).hexdigest()
        sample = {k: base64.b64encode(v).decode() for k, v in files.items()}
        info = dict(
            operator="Example",
            case_id=1,
            source_fingerprint=patch.content_digest(),
            measurement_id="synthetic",
        )
        accepted = not patch.diff or value < self.previous
        self.previous = min(self.previous, value)
        expected = dict(
            operator="Example",
            case=1,
            soc="fixture",
            measurement_id="synthetic",
            fingerprint=patch.content_digest(),
            version=self.plans[str(step)]["version"] if patch.diff else 0,
        )
        return expected, dict(
            samples=[sample] * 5,
            command_pass=dict(exit_code=0, source_fingerprint=patch.content_digest()),
            precision=dict(
                **info, status="PASS", exit_code=0, atol=0.01, rtol=0.01, max_abs=0
            ),
            latency=dict(
                **info,
                soc="fixture",
                device=0,
                timing=TIMING,
                evidence_sha256=checksum,
                elapsed_us=value,
                step_kernel_us=[value] * 5,
                accepted=accepted,
            ),
        )


@pytest.mark.parametrize(
    "times,reason,version",
    [
        ([], "fixed_rounds", 0),
        ([11, 9, 10, 8], "fixed_rounds", 2),
        ([11], "fixed_rounds", 0),
        ([9.99, 9.99], "fixed_rounds", 1),
        ([9, 8, 7, 6, 5], "fixed_rounds", 5),
        (["build_failed", 9], "fixed_rounds", 1),
        (["precision_failed"] * 4 + [9], "fixed_rounds", 1),
        ([round(9.9 - i / 10, 2) for i in range(10)], "fixed_rounds", 10),
        (["precision_failed"] * 10, "implementation_blocked", 0),
        (["performance_failed"], "performance_failed", 0),
        (["build_failed"] * 4 + [9], "fixed_rounds", 1),
    ],
)
def test_selection(tmp_path, times, reason, version):
    backend = Fixture(tmp_path, times)
    summary = run(backend)
    assert (summary["reason"], summary["version"]) == (reason, version)
    if reason == "fixed_rounds":
        assert summary["planning_rounds"] == 10
        assert sum(p["repairs"] == 0 for p in backend.calls) == 10
    if len(times) > 3 and times[0] == "build_failed":
        assert [x["repairs"] for x in backend.calls][:5] == [0, 1, 2, 3, 0]
    assert not any(p["version"] >= 10 for p in backend.calls)


def test_resume(tmp_path):
    backend = Fixture(tmp_path, [9, 8, 9])
    assert run(backend, steps=1)["version"] == 1
    summary = run(backend, resume=True)
    assert summary["best_us"] == 8 and summary["cost"]["eval_units"] == 4
    assert len(backend.calls) == 10
    assert summary["planning_rounds"] == 10


def test_budget_does_not_spend_another_scan(tmp_path):
    backend = Fixture(tmp_path, [9, 8])
    summary = run(backend, eval_limit=2)
    assert summary["version"] == 1
    assert summary["cost"]["eval_units"] == 2
    assert len(backend.calls) == 1


def test_resume_rejects_different_budget(tmp_path):
    backend = Fixture(tmp_path, [9, 8])
    run(backend, steps=1)
    with pytest.raises(ValueError):
        run(backend, resume=True, eval_limit=2)


def test_ten_rounds_with_all_repairs(tmp_path):
    backend = Fixture(tmp_path, (["build_failed"] * 3 + [11]) * 10)
    summary = run(backend)
    assert summary["reason"] == "fixed_rounds"
    assert summary["planning_rounds"] == 10 and summary["version"] == 0
    assert [step["repairs"] for step in backend.calls] == [0, 1, 2, 3] * 10


def test_panel_rejected_fast_candidate_cannot_become_parent(tmp_path):
    from open_science.ascendc import panel

    class PanelFixture(Fixture):
        def measure(self, patch, context):
            record = panel.resolve("Exp")
            specs = panel.targets(record)
            expected = dict(
                operator="Exp",
                case=specs[0]["case"],
                measurement_id=specs[0]["measurement_id"],
                targets=specs,
                soc=specs[0]["soc"],
            )
            receipts = [i["receipt"] for i in record["cases"]]
            if not patch.diff:
                return dict(
                    expected, version=0, fingerprint=record["source_fingerprint"]
                ), dict(results=receipts)
            results = []
            for i, spec in enumerate(specs):
                # The first candidate wins on four cases but doubles latency on one.
                value = (
                    1000
                    if i == 0 and context.round_index == 0
                    else 0.01
                    if context.round_index == 0
                    else 1
                )
                self.outcomes[context.round_index] = value
                _, r = super().measure(patch, context)
                for key in ("precision", "latency"):
                    r[key].update(
                        operator="Exp",
                        case_id=spec["case"],
                        measurement_id=spec["measurement_id"],
                    )
                r["precision"].update(
                    precision_protocol=panel.c.PRECISION, checker_passed=True
                )
                r["latency"]["soc"] = spec["soc"]
                results.append(r)
            return dict(
                expected,
                version=1,
                fingerprint=patch.content_digest(),
                parent_us=[r["latency"]["elapsed_us"] for r in receipts],
            ), dict(results=results)

    result = run(PanelFixture(tmp_path, [0, 0]))
    first, rejected, accepted = result["history"]
    assert rejected["elapsed_us"] < accepted["elapsed_us"]
    assert not rejected["accepted"] and accepted["accepted"]
    assert accepted["parent_ids"] == [first["candidate_id"]]
    assert result["best_id"] == accepted["candidate_id"]
