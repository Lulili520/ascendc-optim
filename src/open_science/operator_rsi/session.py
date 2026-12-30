"""Bind device settings to single, batch and held-out OpenRSI runs."""

import sys
from dataclasses import dataclass
from pathlib import Path

from open_science import PROJECT
from open_science.ascendc.device import Device
from open_science.ascendc.live import Live
from open_science.core.contracts import Patch
from open_science.core.files import read, save

from .controller import run


@dataclass(frozen=True)
class Session:
    device: Device
    eval_limit: int
    steps: int | None = None
    source: str = "auto"

    def __post_init__(self):
        if self.eval_limit < 1 or (self.steps is not None and self.steps < 1):
            raise ValueError("评测预算和轮数必须为正整数")
        if (
            not self.device.host
            and not Path("/data/lu/activate_evokernel.sh").is_file()
        ):
            raise RuntimeError(
                "本机无昇腾环境，请用 --host 指定 SSH 配置别名，或运行 replay"
            )

    def launch(
        self,
        root,
        name,
        case,
        *,
        frozen=None,
        baseline=False,
        resume=False,
        provider=None,
        use_memory=True,
    ):
        root = root.resolve()
        provider = provider or self.source
        settings = dict(
            operator=name,
            provider=provider,
            case=case,
            baseline=baseline,
            frozen=frozen.model_dump(mode="json") if frozen else None,
            eval_limit=self.eval_limit,
        )
        if resume:
            if read(root / "task.json") != settings:
                raise ValueError("cannot resume with changed run settings")
        elif root.exists():
            raise FileExistsError(f"output already exists: {root}")
        if not baseline and frozen is None:
            from open_science.harness.runner import preflight

            preflight(None)
        backend = Live(
            root,
            PROJECT,
            name,
            case,
            self.device,
            provider=provider,
            baseline=baseline,
            resume=resume,
            frozen=frozen,
            use_memory=use_memory,
        )
        if not resume:
            save(root / "task.json", settings)
        print(
            f"OpenRSI · {name} {backend.panel_cases if case is None else case} · {root}",
            file=sys.stderr,
        )
        return run(
            backend,
            resume=resume,
            steps=self.steps,
            baseline=baseline,
            eval_limit=self.eval_limit,
        )

    def batch_task(self, root, task, resume, *, baseline):
        return self.launch(
            root,
            task["operator"],
            None if "cases" in task else task["case"],
            provider=task["provider"],
            baseline=baseline,
            resume=resume,
        )

    def study_case(self, root, operator, case, patch):
        seed_only = patch is not None and not patch.diff
        return self.launch(
            root,
            operator,
            case,
            frozen=None if seed_only else patch,
            use_memory=False,
            baseline=seed_only,
            resume=(root / "rsi/state.sqlite").exists(),
        )


def resume_run(device, root, steps=None):
    settings = read(root / "task.json")
    session = Session(device, settings["eval_limit"], steps, settings["provider"])
    frozen = settings["frozen"]
    return session.launch(
        root,
        settings["operator"],
        settings["case"],
        frozen=Patch.model_validate(frozen) if frozen else None,
        baseline=settings["baseline"],
        resume=True,
    )
