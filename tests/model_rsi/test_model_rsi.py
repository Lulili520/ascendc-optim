import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from open_science.agent_rsi.state import freeze
from open_science.ascendc.contract import digest
from open_science.cli.arguments import parse_args
from open_science.core.files import save, sha
from open_science.harness import planning_packet, runner
from open_science.model_rsi import dataset, state, trainer


def test_no_training_by_default(tmp_path):
    args = parse_args(["model-sft", str(tmp_path)])
    assert not args.train and args.parent is None
    with pytest.raises(ValueError, match="complete generation"):
        dataset.build([tmp_path], tmp_path.parent / "bad-output")


def test_diagnosis_needs_qwen_and_supplied_evidence():
    traced = dict(planning=dict(modules=["taxonomy", "cost-model"]))
    groups = [
        [dict(operator=k, outcome="planning_invalid", agent_inputs=traced)]
        for k in ("A", "B")
    ]
    assert dataset.diagnosis(groups, runner.MODEL)[0]["route"] == "model_review"
    assert dataset.diagnosis(groups, "teacher")[0]["route"] == "teacher_history"
    assert not dataset.diagnosis(groups[:1], runner.MODEL)
    groups[0][0]["failure_type"] = "agent_config"
    assert not dataset.diagnosis(groups, runner.MODEL)


def test_targets_and_token_boundary():
    design = dict(
        task="task",
        current="code",
        evidence=[],
        problem="cost",
        optimization=dict(bottleneck={}),
    )
    targets = dataset.targets(design, dict(source_fingerprint="id", work={}))
    assert set(targets) == {"bottleneck", "strategy", "source"}
    assert "source_fingerprint" not in targets["strategy"]["planning"]
    row = dataset.example(
        "strategy",
        dict(parent_us={"1": 10}),
        targets["strategy"],
        dict(evidence="secret"),
    )
    assert "secret" not in json.dumps(row["messages"])

    class Tokens:
        eos_token_id = 9

        def apply_chat_template(self, messages, **kw):
            assert [x["role"] for x in messages] == ["system", "user"]
            return "prompt"

        def encode(self, text, **kw):
            return [1, 2] if text == "prompt" else [3, 4]

    assert trainer.encode(Tokens(), row) == ([1, 2], [3, 4, 9])


def test_manifest_and_holdout(tmp_path, monkeypatch):
    sample = dataset.example(
        "knowledge", {"mechanism": "X"}, {"risk": "Y"}, dict(family="test")
    )
    raw = dataset.dump(sample).encode()
    manifest = dict(
        schema="planning-sft-v1",
        role="planning",
        model=runner.MODEL,
        data_sha256=sha(raw),
        counts={"knowledge": 1},
        reserved=[],
    )
    save(tmp_path / "manifest.json", dict(manifest, id=digest(manifest)))
    (tmp_path / "sft.jsonl").write_bytes(raw)
    monkeypatch.setattr(dataset, "reserved", lambda: set())
    assert len(trainer.examples(tmp_path)[2]) == 1
    monkeypatch.setattr(dataset, "reserved", lambda: {"test"})
    with pytest.raises(ValueError, match="held-out"):
        trainer.examples(tmp_path)
    (tmp_path / "sft.jsonl").write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="changed"):
        trainer.examples(tmp_path)


def test_adapter_bound_only_to_planner(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    save(adapter / "adapter_config.json", {})
    weights = adapter / "adapter_model.safetensors"
    weights.write_bytes(b"mock")
    base = dict(config="config", weights="weights")
    doc = state.publish(adapter, base=base)
    assert state.verify(adapter, base) == doc
    monkeypatch.setenv("OPENRSI_PLANNER_ADAPTER", str(adapter))
    frozen = freeze(tmp_path / "agent", "cloud", profile=runner.PLANNER)
    project = tmp_path / "project"
    source = project / "op_kernel/test.cpp"
    source.parent.mkdir(parents=True)
    source.write_text("void kernel_example() {}")
    save(tmp_path / "device.json", {"compute": {"aiv_core_count": 48}})
    payload = dict(
        project=str(project),
        host_files=[],
        kernel_files=[str(source)],
        device=str(tmp_path / "device.json"),
        case_ids=["1"],
        strategy_output_contract=dict(
            optional_proposal_fields=[],
            work_keys=["gm_bytes"],
            patterns=["elementwise"],
            engines=["aiv"],
            text_array_fields=["shape_model"],
        ),
        knowledge_contract={"core": {"taxonomy": {"routes": {"memory": {}}}}},
        source_fingerprint="fp",
    )

    fields = planning_packet.response_schema(payload)["properties"]
    plan, empty = fields["planning"]["anyOf"]
    assert empty == {"type": "null"}
    assert plan["properties"]["shape_model"]["items"] == {"type": "string"}
    assert "source_fingerprint" not in plan["required"]
    assert fields["proposal"]["properties"]["experiment"]["anyOf"][0]["properties"][
        "effects"
    ]["required"] == ["1"]

    def invoke(state, model, backend, message, log, output, schema, timeout, stage):
        if stage is None:
            assert "void kernel_example() {}" in message
            assert "aiv_core_count" in message
            save(
                output,
                dict(proposal={"version": 3}, planning={"pattern": "elementwise"}),
            )
        return SimpleNamespace(returncode=0, model=model)

    monkeypatch.setattr(runner, "_invoke", invoke)
    monkeypatch.setattr(runner.provider, "relay", lambda model, **kw: nullcontext())
    for role in ("planning", "implementation", "compile_fix"):
        with (tmp_path / "log").open("w") as log:
            result = runner.run(
                frozen,
                cwd=tmp_path,
                log=log,
                message="test",
                stage=({"stage": role}, payload, None),
            )
        assert result.model == (state.alias(adapter) if role == "planning" else "cloud")
    assert (
        json.loads((project / "strategy/planning.json").read_text())[
            "source_fingerprint"
        ]
        == "fp"
    )
    monkeypatch.delenv("OPENRSI_PLANNER_ADAPTER")
    with pytest.raises(ValueError, match="冻结版本"):
        frozen.check()
    weights.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="changed"):
        state.verify(adapter, base)
