"""One explicit invocation advances a frozen model-learning cycle."""

import fcntl

from open_science.ascendc.contract import digest
from open_science.core.files import read, save

from . import dataset, review, trainer


def cycle(args):
    if args.train and (not args.execute or not args.output):
        raise ValueError("training a cycle requires --execute --train --output")
    if args.dry_run and args.execute:
        raise ValueError("--dry-run cannot call Codex")
    work = args.work.resolve()
    inputs = [p.resolve() for p in args.generations]
    if any(work.is_relative_to(p) for p in inputs):
        raise ValueError("place cycle outside source generations")
    work.mkdir(parents=True, exist_ok=True)
    raw, approved = work / "raw", work / "approved"
    with (work / "cycle.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not raw.exists():
            try:
                dataset.build(inputs, raw, args.per_operator)
            except dataset.NoEligibleSamples:
                report = dict(
                    review=dict(status="no_eligible_samples", pending=0, approved=0)
                )
                save(work / "progress.json", report)
                return report
        manifest = read(raw / "manifest.json")
        if manifest["cap"] != args.per_operator or [
            (x["path"], x["decision"]) for x in manifest["archives"]
        ] != [(str(p), digest(read(p / "decision.json"))) for p in inputs]:
            raise ValueError("cycle sources changed, use a new work directory")
        report = dict(review=review.run(raw, approved, args.execute, args.limit))
        if approved.exists() and not report["review"]["pending"]:
            save(work / "progress.json", dict(report, training=dict(mode="preparing")))
            args.dataset = approved
            report["training"] = trainer.prepare(args)
        save(work / "progress.json", report)
        return report
