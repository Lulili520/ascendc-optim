"""Both replay and live measurements must supply the original five CSV pairs."""

import base64
import csv
import hashlib
import io
import math
import statistics

from open_science.core.contracts import EvaluationDraft, Metric, ValidityFlag, digest
from open_science.core.protocols.components import BaseEvaluator
from open_science.core.protocols.errors import EvaluationError, RecoveredFailure

from .contract import PRECISION, TIMING

FLAGS = ("patch_verified", "precision_pass", "evidence_valid")
CSV_NAMES = ("kernel_details.csv", "api_statistic.csv")


def require(condition, reason):
    if not condition:
        raise EvaluationError(reason)


def verify(receipt, expected, *, replay=False):
    p, t = receipt["precision"], receipt["latency"]
    fp = expected["fingerprint"]
    require(
        receipt["command_pass"] == {"exit_code": 0, "source_fingerprint": fp}
        and p["status"] == "PASS"
        and p["exit_code"] == 0
        and (
            p.get("atol") == p.get("rtol") == 0.01
            if replay
            else p.get("precision_protocol") == PRECISION
            and p.get("checker_passed") is True
        ),
        "invalid precision evidence",
    )
    require(
        p["operator"] == t["operator"] == expected["operator"]
        and p["case_id"] == t["case_id"] == expected["case"]
        and p["source_fingerprint"] == t["source_fingerprint"] == fp
        and p["measurement_id"] == t["measurement_id"] == expected["measurement_id"]
        and t["device"] == 0
        and t["soc"] == expected["soc"]
        and t["timing"] == TIMING,
        "mixed source, case, hardware or timing",
    )
    steps = []
    checksum = hashlib.sha256()
    require(len(receipt["samples"]) == 5, "expected five sample directories")
    for sample in receipt["samples"]:
        for name in CSV_NAMES:
            data = base64.b64decode(sample[name], validate=True)
            require(data, "empty device CSV")
            checksum.update(name.encode() + b"/.\0" + data)
            if name == CSV_NAMES[0]:
                rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
                values = [float(r["Duration(us)"]) for r in rows]
                require(
                    values and all(math.isfinite(v) and v >= 0 for v in values),
                    "bad duration",
                )
                steps.append(math.fsum(values))
    require(checksum.hexdigest() == t["evidence_sha256"], "CSV checksum mismatch")
    require(
        len(t["step_kernel_us"]) == 5
        and all(
            x > 0 and math.isclose(x, y)
            for x, y in zip(steps, t["step_kernel_us"], strict=True)
        ),
        "invalid invocation totals",
    )
    # PerfEvaluator sums per kernel name before summing each invocation.
    # Flat fsum above checks the CSV totals but can round differently at .005.
    us = round(statistics.median(t["step_kernel_us"]), 2)
    require(
        t["elapsed_us"] == us > 0 and isinstance(t["accepted"], bool), "invalid median"
    )
    return us


class DeviceEvaluator(BaseEvaluator):
    primary_metric = "elapsed_us"
    direction = "minimize"
    required_flags = FLAGS
    replay_safe = False

    def __init__(self, backend):
        self.backend = backend
        self.mode = backend.mode
        self.version = backend.identity

    def evaluate(self, problem, implementation, fidelity, *, context=None):
        require(fidelity == "full" and problem == self.backend.problem, "wrong task")
        packet = self.backend.measure(implementation.artifact, context)
        return self.result(packet)

    def recover(self, context):
        packet = self.backend.lookup(context)
        if packet is not None:
            try:
                return self.result(packet)
            except EvaluationError as exc:
                raise RecoveredFailure(str(exc), usage=exc.usage) from exc

    def result(self, packet):
        expected, receipt = packet
        if receipt.get("failure"):
            raise EvaluationError(
                receipt["failure"], details=str(receipt["detail"])[:8192]
            )
        try:
            if "targets" in expected:
                from .panel import aggregate

                latency = aggregate(expected, receipt)
                us = latency["elapsed_us"]
            else:
                us = verify(receipt, expected, replay=self.mode == "mock")
                latency = receipt["latency"]
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise EvaluationError(
                "malformed measurement evidence", details=str(exc)
            ) from exc
        require(expected["version"] != 0 or latency["accepted"], "unaccepted baseline")
        return EvaluationDraft(
            metrics=(Metric(name="elapsed_us", value=us),),
            validity_flags=tuple(ValidityFlag(name=f, passed=True) for f in FLAGS),
            trace_message=f"{self.version} / {us:.2f} us",
            instance_set_digest=digest(
                {
                    "measurement": expected.get("targets", expected["measurement_id"]),
                    "timing": TIMING,
                    "soc": expected["soc"],
                }
            ),
            artifacts=({"panel": latency["panel"]} if "panel" in latency else {})
            | {
                key: latency[key]
                for key in (
                    *(("step_kernel_us",) if "panel" not in latency else ()),
                    "evidence_sha256",
                    "source_fingerprint",
                    "accepted",
                    "case_id",
                    "soc",
                    "measurement_id",
                )
            }
            | {
                "backend": self.version,
                "version": expected["version"],
                "operation_id": expected.get("operation", ""),
                "precision_metrics": receipt.get("precision", {}).get(
                    "checker_metrics", {}
                ),
            },
        )
