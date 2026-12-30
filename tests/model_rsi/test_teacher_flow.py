from types import SimpleNamespace

import pytest

from open_science.ascendc.contract import digest
from open_science.core.files import save, sha
from open_science.harness import runner
from open_science.model_rsi import checkpoint, dataset, review, state, trainer


def test_gap_routes_only_after_matching_context():
    groups = [
        [
            dict(
                id=n,
                operator=n,
                outcome="planning_invalid",
                diagnostic="UB capacity",
                agent_inputs=dict(planning=dict(modules=["taxonomy", "cost-model"])),
            )
        ]
        for n in ("A", "B")
    ]
    (gap,) = dataset.diagnosis(groups, runner.MODEL)
    assert gap["capability"] == "capacity" and gap["route"] == "check_retrieval"
    for (r,) in groups:
        r["agent_inputs"]["planning"]["modules"].append("tiling")
    (gap,) = dataset.diagnosis(groups, runner.MODEL)
    assert gap["route"] == "model_review" and gap["evidence"] == ["A", "B"]


def fixture(root):
    jobs = {}
    ctx = dict(sources={"x.cpp": "int capacity = 5;"}, references={})
    job = dict(context=ctx, meta=dict(family="demo", operator="X"))
    jobs[digest(job)] = job
    rows = [
        dataset.example(task, ctx, dict(answer=task), job["meta"])
        for task in ("strategy", "source")
    ]
    raw = "".join(dataset.dump(x) + "\n" for x in rows).encode()
    manifest = dict(
        schema="planning-sft-v1",
        role="planning",
        model=runner.MODEL,
        data_sha256=sha(raw),
        counts={"strategy": 1, "source": 1},
        reserved=[],
        knowledge=trainer.digest_knowledge(),
        teaching=digest(jobs),
    )
    save(root / "teaching.json", jobs)
    save(root / "manifest.json", dict(manifest, id=digest(manifest)))
    (root / "sft.jsonl").write_bytes(raw)
    return job


def test_independent_review_resume_and_rejection(tmp_path, monkeypatch):
    src, dest = tmp_path / "source", tmp_path / "approved"
    fixture(src)
    calls = []

    def fake(state, *, message, output, **kwargs):
        calls.append(message)
        if message.startswith(review.TEACH):
            result = dict.fromkeys(review.FIELDS, "check")
            result.update(source="x.cpp", quote="int capacity", grounded=True)
        else:
            result = dict.fromkeys(review.CRITERIA, True)
            result.update(reason="checked", correct='"task":"source"' not in message)
        save(output, result)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner, "run", fake)
    monkeypatch.setattr(runner, "default_codex_model", lambda: "codex")
    assert review.run(src, dest)["pending"] == 3 and not calls
    assert review.run(src, dest, True, 1)["pending"] == 2 and not dest.exists()
    assert len(calls) == 2 and calls[1].startswith(review.AUDIT)
    report = review.run(src, dest, True)
    assert report["approved"] == 2 and report["rejected"] == 1
    _, manifest, rows = trainer.examples(dest)
    assert manifest["counts"] == {"strategy": 1, "correction": 1}
    assert (
        next(r for r in rows.values() if r["task"] == "correction")["meta"][
            "verified_device"
        ]
        is False
    )
    assert review.run(src, dest, True)["processed"] == 0 and len(calls) == 4
    save(dest / "audit.json", {})
    with pytest.raises(ValueError, match="review"):
        trainer.examples(dest)


def test_hallucinated_evidence_is_rejected(tmp_path, monkeypatch):
    job = fixture(tmp_path)
    monkeypatch.setattr(
        review,
        "call",
        lambda *a: dict(
            grounded=True, **dict.fromkeys(review.FIELDS, "missing source")
        ),
    )
    assert review.correct(job, tmp_path) is None


def test_checkpoint_and_stratified_replay(tmp_path):
    rows = {
        i: dict(task="source" if i < 9 else "strategy", meta={"family": "X"})
        for i in range(10)
    }
    keys = list(trainer.stratified(rows, rows, 42))
    assert 9 in keys[:2] and keys == list(trainer.stratified(rows, rows, 42))
    folder = tmp_path / "step-10"
    folder.mkdir()
    for file in checkpoint.FILES:
        (folder / file).write_bytes(b"example")
    digest_id = state.files_hash(folder, checkpoint.FILES)
    folder = folder.rename(tmp_path / f"step-10-{digest_id[:12]}")
    save(
        tmp_path / "latest.json",
        dict(identity="v1", step=10, files=state.files_hash(folder, checkpoint.FILES)),
    )
    assert checkpoint.latest(tmp_path, "v1", True) == (folder, 10)
    with pytest.raises(ValueError, match="incompatible"):
        checkpoint.latest(tmp_path, "v2", True)
    (folder / "optimizer.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        checkpoint.latest(tmp_path, "v1", True)


def test_retirement_filters_new_and_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "PROJECT", tmp_path)
    rows = {k * 64: {} for k in "abcd"}
    save(tmp_path / "runs/model-rsi/retired.json", {"a" * 64: "过期", "b" * 64: "错误"})
    new, replay, info = trainer.eligible(rows, {"a" * 64, "c" * 64})
    assert new == ["d" * 64] and replay == {"c" * 64}
    assert info["excluded"] == 2 and info["already_in_parent"] == 1


def test_optimizer_restore_without_training(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")

    class Net:
        def save_pretrained(self, path, **kwargs):
            path.mkdir()
            save(path / "adapter_config.json", {})
            (path / "adapter_model.safetensors").write_bytes(b"mock")

    class Optimizer:
        def state_dict(self):
            return dict(step=4)

        def load_state_dict(self, state):
            self.step = state["step"]

    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: torch.tensor([5]))
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda x: None)
    opt = Optimizer()
    checkpoint.persist(tmp_path, "a", 4, Net(), opt, 1.2)
    saved = checkpoint.latest(tmp_path, "a", True)
    assert checkpoint.restore(saved, opt) == (4, 1.2)
    assert opt.step == 4
