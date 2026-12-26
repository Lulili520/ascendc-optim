"""Exchange candidate patches and durable evaluation receipts with the NPU."""

import base64
import json
import re
import tempfile
from pathlib import Path

from open_science.cannbench.catalog import problem_for, task
from open_science.core.files import read, save, sha
from open_science.knowledge.memory import freeze

from . import contract, panel, performance_context
from .contract import fingerprint, profile, sources
from .patches import normalize, replay


class Live:
    mode = "real"
    identity = "direct-launch-v1"

    def __init__(
        self,
        root,
        project,
        name,
        case,
        device,
        *,
        baseline=False,
        resume=False,
        frozen=None,
        provider="auto",
        use_memory=True,
        agent_state=None,
        inherit=None,
    ):
        self.root, self.case, self.device = root.resolve(), case, device
        self.project = project.resolve()
        self.agent_state = agent_state
        self.inherit = inherit
        if agent_state:
            agent_state.check()
        method = agent_state.root if agent_state else project
        self.fixed = case is None
        self.verify_v0 = bool(frozen and frozen.repo_ref.endswith("/910b2c-v0"))
        if self.verify_v0:
            self.identity = "direct-launch-910b2c-verify-v1"
            if provider == "auto":
                provider = panel.resolve(name)["provider"]
        if self.fixed:
            record = panel.resolve(name)
            self.identity = "direct-launch-910b2c-panel-v1"
            self.targets = panel.targets(record)
            self.panel_cases = [s["case"] for s in self.targets]
            self.case = case = self.panel_cases[0]
            provider = record["provider"]
        self.row = task(project, name, case, provider)
        self.name = self.row["operator"]
        self.provider = self.row["provider"]
        self.starter = self.root / "starter"
        self.frozen = frozen
        self.baseline = baseline or frozen is not None
        request = dict(
            action="probe",
            operator=self.name,
            case=case,
            baseline=self.baseline,
            provider=self.provider,
        )
        # Freeze the same device and representative inputs on resume. Held-out
        # studies and verification runs must not receive data from other cases.
        context_path = self.root / "baseline-panel.json"
        directory = None
        self.logical_device = None
        if self.fixed:
            self.logical_device = self.targets[0]["logical_device"]
            self.registry = panel.restore(self.row, self.starter, resume)
            for spec in {
                s["logical_device"]: s
                for s in self.targets[1:]
                if s["logical_device"] != self.logical_device
            }.values():
                probe = device.request(
                    dict(
                        request,
                        case=spec["case"],
                        logical_device=spec["logical_device"],
                    )
                )
                if probe["measurement_id"] != spec["measurement_id"]:
                    raise ValueError("V0 secondary device changed")
        elif resume:
            frozen_panel = read(context_path)
            self.logical_device = frozen_panel.get("logical_device")
        elif self.verify_v0:
            self.logical_device = panel.targets(panel.resolve(self.name))[0][
                "logical_device"
            ]
        elif use_memory and not self.baseline:
            directory = performance_context.baseline_directory(project, device)
            if directory:
                queue = read(directory / "queue.json")
                card = read(directory / "assignments.json").get(self.name)
                if card is not None and any(
                    t["operator"] == self.name and t["provider"] == self.provider
                    for t in queue["tasks"]
                ):
                    self.logical_device = queue["devices"][str(card)]
        if self.logical_device is not None:
            request["logical_device"] = self.logical_device
        info = device.request(request)
        meta = json.loads(info["meta_json"])
        entry = contract.entry(self.name)
        self.meta = contract.spec(entry, case, meta["runtime"], self.provider)
        self.measurement = contract.digest(self.meta)
        if self.measurement != info[
            "measurement_id"
        ] or self.measurement != contract.digest(meta):
            raise ValueError(
                "local and device assets, official inputs or runtime disagree"
            )
        if self.fixed and self.measurement != self.targets[0]["measurement_id"]:
            raise ValueError("V0 device or runtime changed")
        if self.verify_v0:
            panel.restore(self.row, self.starter, resume)
        elif not resume and not self.fixed:
            normalize(project, self.row, self.starter)
        self.problem, self.seed = problem_for(
            self.row,
            "_".join(map(str, self.panel_cases)) if self.fixed else case,
            self.starter,
            self.identity,
        )
        self.seed_fp = fingerprint(self.starter)
        if inherit:
            from open_science.core.contracts import Patch

            patch = Patch.model_validate(inherit["patch"])
            if (
                not self.fixed
                or patch.repo_ref != self.seed.repo_ref
                or patch.base_digest != self.seed.base_digest
            ):
                raise ValueError("inherited source mismatch")
            with tempfile.TemporaryDirectory() as tmp:
                self.seed_fp = replay(self.starter, patch, Path(tmp) / "seed")
            if self.seed_fp != inherit["fingerprint"]:
                raise ValueError("inherited patch fingerprint mismatch")
            self.seed = patch
        if frozen is not None:
            if (
                (not frozen.diff and not (baseline and self.verify_v0))
                or frozen.base_digest != self.seed.base_digest
                or frozen.repo_ref != self.seed.repo_ref
            ):
                raise ValueError("expected a nonempty patch from the same source tree")
        self.hardware = info["hardware"]
        self.sdk = info["sdk"]
        lock = self.root / "knowledge-lock.json"
        if resume:
            self.knowledge = read(lock)
        elif use_memory and not self.baseline:
            self.knowledge = freeze(
                method / "memory",
                contract.digest(self.targets) if self.fixed else self.measurement,
                **({"project": method} if agent_state else {}),
            )
        else:
            self.knowledge = dict(version=None, entries=[])
        if self.fixed:
            fp = self.seed_fp
            self.panel = dict(
                status="complete",
                source_fingerprint=fp,
                registry=panel.V0,
                logical_device=self.logical_device,
                aggregation="geometric_mean",
                max_regression_pct=5,
                cases=[
                    dict(
                        performance_context.measured(
                            x["meta"],
                            fp,
                            inherit["results"][i] if inherit else x["receipt"],
                        ),
                        **spec,
                    )
                    for i, (x, spec) in enumerate(
                        zip(record["cases"], self.targets, strict=True)
                    )
                ],
            )
            if resume and read(context_path) != self.panel:
                raise ValueError("V0 panel changed")
            if not resume:
                save(context_path, self.panel)
        elif resume:
            self.panel = frozen_panel
        else:
            self.panel = (
                performance_context.panel(
                    directory, self.meta, fingerprint(self.starter)
                )
                if directory
                else dict(status="unavailable", cases=[])
            )
            self.panel["logical_device"] = self.logical_device
            save(context_path, self.panel)
        pin = dict(
            baseline_panel=contract.digest(self.panel),
            knowledge=contract.digest(self.knowledge),
            agent_state=agent_state.id if agent_state else None,
            inherited=contract.digest(inherit) if inherit else None,
            prompts=contract.tree_hash(method / "prompts"),
            policy=sha((method / "AGENTS.md").read_bytes()),
            measurement_id=self.measurement,
            base=self.seed.base_digest,
            frozen=frozen.content_digest() if frozen else None,
            worker=contract.device_version(),
            diagnostics=getattr(device, "diagnostics", False),
            controller=contract.tree_hash(
                Path(__file__).parents[1], contract.ROOT / "run.py"
            ),
            hardware={k: v for k, v in self.hardware.items() if k != "collected_at"},
            skills=contract.tree_hash(method / "skills"),
            domain_knowledge=contract.tree_hash(method / "knowledge"),
        )
        if resume and read(self.root / "pinned.json") != pin:
            raise ValueError("device, method, task or starter changed")
        contract.write(self.root / "local/hardware" / "device_0.json", self.hardware)
        if not self.baseline:
            profile(self.hardware)
        if not resume:
            save(lock, self.knowledge)
        save(self.root / "pinned.json", pin)

    def folder(self, i):
        return self.root / "attempts" / str(i)

    def cache(self, context):
        return self.root / "receipts" / (sha(context.operation_id.encode()) + ".json")

    def recover_action(self, context, model):
        cache = self.cache(context)
        if cache.is_file():
            return model.model_validate_json(cache.read_bytes())

    def read_plan(self, token):
        if not re.fullmatch("[a-f0-9]{64}", token):
            raise ValueError("invalid plan reference")
        plan = read(self.root / "plans" / (token + ".json"))
        if contract.digest(plan) != token:
            raise ValueError("plan changed after freezing")
        return plan

    def failure_stage(self, i):
        path = self.folder(i) / "failure.json"
        return read(path)["failure"] if path.exists() else "implementation_failed"

    def measure(self, patch, context):
        i = context.round_index
        req = dict(
            action="evaluate",
            run=context.run_id,
            operation=sha(context.operation_id.encode()),
            operator=self.name,
            provider=self.provider,
            case=self.case,
            round=i,
            baseline=self.baseline,
            measurement_id=self.measurement,
            base=fingerprint(self.starter),
            version=0,
            fingerprint=self.seed_fp,
        )
        if self.logical_device is not None:
            req["logical_device"] = self.logical_device
        if self.fixed:
            req["targets"] = self.targets
        if self.verify_v0:
            req["seed_changes"] = {
                f"op_kernel/{k}": base64.b64encode(
                    (self.starter / "op_kernel" / k).read_bytes()
                ).decode()
                for k in panel.resolve(self.name)["files"]
            }
        if self.inherit and patch == self.seed:
            req["inherited"] = contract.digest(self.inherit["results"])
        if patch != self.seed:
            folder = self.folder(i)
            plan = self.read_plan(read(folder / "action.json")["plan_id"])
            v = plan["version"]
            with tempfile.TemporaryDirectory() as d:
                target = Path(d) / "tree"
                fp = replay(self.starter, patch, target)
                parent = self.starter if self.frozen else folder / f"{self.name}_{v}"
                old = sources(parent)
                if self.fixed:
                    original = normalize(self.project, self.row, Path(d) / "original")
                    req["parent_changes"] = {
                        k: base64.b64encode(data).decode()
                        for k, data in old.items()
                        if original[k] != data
                    }
                    prior = read(self.root / "accepted" / f"{v}.json")
                    if prior["source_fingerprint"] != plan["source"]:
                        raise ValueError("unverified panel parent")
                    req["parent_us"] = [s["elapsed_us"] for s in prior["panel"]]
                    if not self.frozen:
                        req["initial_us"] = panel.initial_times(self.name)
                    if (
                        self.agent_state
                        and (
                            getattr(self.device, "diagnostics", False)
                            or plan.get("probe_case") is not None
                        )
                        and not any(
                            "diagnostic" in r
                            for f in (self.root / "evidence").glob("*.json")
                            for r in read(f).get("results", [])
                        )
                    ):
                        req["diagnostic_case"] = plan.get(
                            "probe_case",
                            max(prior["panel"], key=lambda p: p["elapsed_us"])["case"],
                        )
                if fingerprint(parent) != plan["source"]:
                    raise ValueError("selected parent changed")
                edits = {
                    k: base64.b64encode(data).decode()
                    for k, data in sources(target).items()
                    if data != old[k]
                }
                if not edits or any(not k.startswith("op_kernel/") for k in edits):
                    raise ValueError("no legal kernel change")
            req.update(
                parent=plan["source"], version=v + 1, changes=edits, fingerprint=fp
            )
            if self.frozen:
                req["verify_only"] = True
            else:
                child = folder / f"{self.name}_{v + 1}"
                if fp != fingerprint(child):
                    raise ValueError("patch does not reproduce implementation")
                req.update(
                    strategy=plan["strategy"],
                    planning=plan["planning"],
                    implementation=read(child / "strategy/implementation.json"),
                )
        req["request"] = contract.digest(req)
        save(self.cache(context), req)
        return self.record(req, self.dispatch(req, False))

    def dispatch(self, req, lookup):
        if not self.fixed:
            return self.device.request(dict(req, action="lookup") if lookup else req)
        if not req["version"]:
            if self.inherit:
                return dict(results=self.inherit["results"])
            return dict(results=[i["receipt"] for i in self.registry["cases"]])
        groups = {}
        for spec in req["targets"]:
            groups.setdefault(spec["logical_device"], []).append(spec)
        first = Live._groups(self, req, lookup, groups)
        if not first or first.get("failure") or "initial_us" not in req:
            return first
        values = [r["latency"]["elapsed_us"] for r in first["results"]]
        if (
            contract.panel_gate(req["parent_us"], values, req["initial_us"])
            == "confirm"
        ):
            retry = dict(
                req, operation=contract.digest([req["operation"], "confirmation"])
            )
            retry.pop("diagnostic_case", None)
            if len(groups) == 1:
                retry["reuse_panel"] = req["operation"]
            second = Live._groups(self, retry, lookup, groups)
            if not second or second.get("failure"):
                return dict(second, first_results=first["results"]) if second else None
            first["confirmation"] = second["results"]
        return first

    def _groups(self, req, lookup, groups):
        results = {}
        phases = ["both"] if len(groups) == 1 else ["precision", "performance"]
        if req.get("reuse_panel"):
            phases = ["performance"]
        for phase in phases:
            for logical, group in groups.items():
                part = dict(
                    req,
                    panel_operation=req.get("reuse_panel", req["operation"]),
                    phase=phase,
                    group=group,
                    logical_device=logical,
                    case=group[0]["case"],
                    operation=contract.digest([req["operation"], phase, logical]),
                )
                del part["request"]
                part["request"] = contract.digest(part)
                response = self.device.request(
                    dict(part, action="lookup") if lookup else part
                )
                if not response or response.get("failure"):
                    return response
                if phase != "precision":
                    for spec, r in zip(group, response["results"], strict=True):
                        results[spec["case"]] = r
        return dict(results=[results[s["case"]] for s in req["targets"]])

    def lookup(self, context):
        if not self.cache(context).exists():
            return None
        req = read(self.cache(context))
        if (
            contract.digest({k: v for k, v in req.items() if k != "request"})
            != req["request"]
        ):
            raise ValueError("altered request")
        receipt = self.dispatch(req, True)
        return self.record(req, receipt) if receipt else None

    def record(self, req, response):
        save(self.root / "evidence" / (req["operation"] + ".json"), response)
        if response.get("failure"):
            save(self.folder(req["round"]) / "failure.json", response)
        else:
            if self.fixed:
                data = panel.aggregate(req, response)
                if data["accepted"]:
                    save(self.root / "accepted" / f"{req['version']}.json", data)
                p = response["results"][0]["precision"]
            else:
                p = response["precision"]
            save(
                self.root / "inputs" / f"{req['version']}.json",
                {k: p[k] for k in ("input_metadata", "output_shape", "output_dtype")},
            )
        return dict(req, soc=self.meta["runtime"]["soc"]), response
