"""Replay only the historical, unmodified Exp seed. No device or model fallback."""

import base64
import io
import json
import tarfile

from open_science.cannbench.catalog import problem_for, task
from open_science.core.contracts import ResourceUsage
from open_science.core.files import sha

from .contract import ROOT, fingerprint
from .evaluator import CSV_NAMES
from .patches import normalize

RECORDING = ROOT / "tests/fixtures/exp-case12.tar.gz"


class Replay:
    mode = "mock"
    identity = "recorded-exp-1"
    case = 12

    def __init__(self, root, project, archive):
        self.root = root
        self.row = task(project, "Exp", self.case)
        self.starter = root / "starter"
        normalize(project, self.row, self.starter)
        self.problem, self.seed = problem_for(
            self.row, self.case, self.starter, self.identity
        )
        data = archive.read_bytes()
        if (
            sha(data)
            != "ac2c8cb5579d037ec15a12bf870c1a08782c0acc0a5b06f59251737c9b7bda74"
        ):
            raise ValueError("unexpected recording")
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            files = {m.name: tar.extractfile(m).read() for m in tar if m.isfile()}
        samples = [
            {
                k: base64.b64encode(
                    files[f"Exp_0/performance/samples/{i}/{k}"]
                ).decode()
                for k in CSV_NAMES
            }
            for i in range(5)
        ]
        self.receipt = dict(
            precision=json.loads(files["Exp_0/precision/precision.json"]),
            latency=json.loads(files["Exp_0/performance/latency.json"]),
            command_pass=json.loads(files["Exp_0/precision/command_pass.json"]),
            samples=samples,
        )

    def measure(self, patch, context):
        if patch != self.seed:
            raise ValueError("recording only supports an unchanged seed")
        return dict(
            operator="Exp",
            case=12,
            version=0,
            soc="Ascend910B2",
            measurement_id=self.receipt["precision"]["measurement_id"],
            fingerprint=fingerprint(self.starter),
        ), self.receipt

    def plan(self, parent, parameters, context):
        # Test the no-action protocol. This says nothing about the real Exp kernel.
        return dict(plan_id=None, version=0, kinds=[]), ResourceUsage()
