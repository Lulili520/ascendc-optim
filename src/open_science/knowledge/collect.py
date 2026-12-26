"""Revalidate archived device evidence before deriving planning hints."""

import re

from open_science.ascendc import contract
from open_science.ascendc.evaluator import verify
from open_science.core.files import read
from open_science.core.protocols.errors import EvaluationError

from .memory import KINDS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def evidence(root, summary, pin):
    measurements = {}
    for path in sorted((root / "evidence").glob("*.json")):
        receipt = read(path)
        if receipt.get("failure"):
            continue
        req = read(root / "receipts" / path.name)
        checksum = req.pop("request")
        require(
            contract.digest(req) == checksum
            and req["action"] == "evaluate"
            and req["operation"] == path.stem
            and req["run"] == summary["run_id"]
            and not req["baseline"]
            and req["operator"] == summary["operator"]
            and req["case"] == summary["case"]
            and req["provider"] == summary["provider"]
            and req["measurement_id"] == pin["measurement_id"],
            "measurement identity mismatch",
        )
        if "targets" in req:
            from open_science.ascendc.panel import aggregate

            latency = aggregate(req, receipt)
            duration = latency["elapsed_us"]
        else:
            duration = verify(
                receipt, dict(req, soc=pin["hardware"]["identity"]["soc"])
            )
            latency = receipt["latency"]
        measurements[path.stem] = (req, duration, latency)
    return measurements


def extract(root, summary):
    pin = read(root / "pinned.json")
    if pin["frozen"] or len(summary["history"]) < 2:
        return
    measurements = evidence(root, summary, pin)
    prior = None
    for candidate in summary["history"]:
        fp = candidate["source_fingerprint"]
        op = candidate.get("operation_id")
        if not op:  # Older summaries identified successful measurements by source.
            matches = [
                k for k, (r, _, _) in measurements.items() if r["fingerprint"] == fp
            ]
            require(len(matches) == 1, "ambiguous source evidence")
            op = matches[0]
        req, us, latency = measurements.pop(op)
        require(req["fingerprint"] == fp, "candidate source mismatch")
        require(
            us == candidate["elapsed_us"]
            and candidate["measurement_id"] == pin["measurement_id"]
            and candidate["evidence_sha256"] == latency["evidence_sha256"]
            and candidate["accepted"] is latency["accepted"]
            and candidate.get("panel") == latency.get("panel")
            and candidate["version"] == req["version"],
            "candidate differs from device evidence",
        )
        if prior is None:
            require(req["version"] == 0 and candidate["accepted"], "invalid baseline")
        else:
            require(
                prior["accepted"]
                and req["parent"] == prior["source_fingerprint"]
                and candidate["parent_ids"] == [prior["candidate_id"]]
                and (
                    req["parent_us"] == [s["elapsed_us"] for s in prior["panel"]]
                    if "targets" in req
                    else candidate["accepted"] == (us < prior["elapsed_us"])
                ),
                "invalid parent or acceptance",
            )
            action = read(root / "attempts" / str(int(req["round"])) / "action.json")
            token = action["plan_id"]
            require(re.fullmatch("[a-f0-9]{64}", token), "bad plan id")
            plan = read(root / "plans" / f"{token}.json")
            kinds = (
                plan["kinds"]
                if plan.get("optimization")
                else sorted(set(plan["kinds"]))
            )
            require(
                contract.digest(plan) == token
                and plan["source"] == req["parent"]
                and plan["parent_id"] == prior["candidate_id"]
                and plan["strategy"] == req["strategy"]
                and plan["planning"] == req["planning"]
                and kinds
                and all(
                    k in KINDS or re.fullmatch(r"experimental:[a-z][a-z0-9_]{2,47}", k)
                    for k in kinds
                )
                and plan["kinds"] == req["strategy"]["strategy"]["kinds"],
                "plan differs from measured request",
            )
            if (
                any(
                    x.get("confirmation_us") is not None
                    for x in candidate.get("panel", [])
                )
                and not candidate["accepted"]
            ):
                continue
            yield dict(
                scope=dict(
                    task=contract.digest(req["targets"])
                    if "targets" in req
                    else pin["measurement_id"],
                    source=req["parent"],
                ),
                run=req["run"],
                operation=req["operation"],
                plan=token,
                kinds=kinds,
                outcome="regression_limit"
                if any(x["regression"] for x in candidate.get("panel", []))
                else "faster"
                if candidate["accepted"]
                else ("tie" if us == prior["elapsed_us"] else "slower"),
                evidence=candidate["evidence_sha256"],
                parent_evidence=prior["evidence_sha256"],
            )
        if candidate["accepted"]:
            prior = candidate


def observations(directory):
    if not directory.is_dir():
        raise ValueError("missing experiment directory")
    for path in sorted(directory.rglob("summary.json")):
        if not (path.parent / "best.json").is_file():
            continue
        report = read(path)
        if report.get("mode") != "real" or report.get("backend") not in {
            "direct-launch-v1",
            "direct-launch-910b2c-panel-v1",
        }:
            continue
        try:
            yield from extract(path.parent, report)
        except (KeyError, TypeError, ValueError, EvaluationError, OSError) as exc:
            raise ValueError(f"invalid experiment evidence at {path}: {exc}") from exc
