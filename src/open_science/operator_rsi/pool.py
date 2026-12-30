"""Schedule operator histories by device and resume from audited receipts."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from time import monotonic

from open_science import PROJECT
from open_science.ascendc import contract as c
from open_science.ascendc import panel
from open_science.ascendc.device import Device
from open_science.ascendc.live import Live
from open_science.core.checkpoint import once
from open_science.core.files import read, save
from open_science.operator_rsi.controller import run

from .audit import audit


def execute_one(root, name, device, state, inherit):
    start = monotonic()
    state.check()
    done = root / "complete.json"
    if not done.exists():
        resume = (root / "rsi/state.sqlite").is_file()
        summary = root / "summary.json"
        if resume and summary.is_file():
            last = read(summary)
            if last["status"] in ("stopped", "completed") and last["reason"] not in (
                "fixed_rounds",
                "implementation_blocked",
            ):
                resume = False
        if root.exists() and not resume:
            # Preserve partial preparations instead of overlaying a failed starter.
            backup = root.with_name(name + ".partial")
            i = 0
            while backup.exists():
                i += 1
                backup = root.with_name(f"{name}.partial.{i}")
            root.rename(backup)
        backend = Live(
            root,
            PROJECT,
            name,
            None,
            device,
            resume=resume,
            agent_state=state,
            inherit=inherit,
        )
        if isinstance(device, Device) and device.host:
            backend.sdk_cache = (
                root.parent.parent
                / "sdk"
                / c.digest(
                    [device.host, device.checkout, backend.sdk, c.device_version()]
                )
            )
            device.sdk(backend.sdk, backend.sdk_cache)
        run(backend, resume=resume)
    result = audit(root, name, state, inherit)
    state.check()
    if done.exists():
        result["seconds"] = read(done)["seconds"]
    else:
        result["seconds"] = round(monotonic() - start, 3)
    once(done, result)
    return result


def batch(root, names, device, state, prior=None):
    root.mkdir(parents=True, exist_ok=True)
    progress = {}
    results = {}

    def task(name):
        inherit = None
        if prior:
            path = prior / name
            inherit = read(path / "winner.json")
            if c.digest(inherit) != read(path / "complete.json")["winner"]:
                raise ValueError("inherited archive changed")
        return execute_one(root / name, name, device, state, inherit)

    # Keep one lane per primary card. Split panels acquire their other card only
    # during its worker calls, never while holding a second physical device.
    lanes = {}
    for name in names:
        progress[name] = dict(status="queued")
        card = panel.targets(panel.resolve(name))[0]["physical_npu"]
        lanes.setdefault(card, []).append(name)
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {}

        def submit(card):
            if lanes[card]:
                name = lanes[card].pop(0)
                pending[pool.submit(task, name)] = (card, name)
                progress[name] = dict(status="running", card=card)

        for card in lanes:
            submit(card)
        save(root / "progress.json", progress)
        while pending:
            future = next(as_completed(pending))
            card, name = pending.pop(future)
            try:
                result = future.result()
                results[name] = result
                progress[name] = dict(
                    status="done",
                    card=card,
                    speedup=result["speedup"],
                    run=result["run"],
                )
            except Exception as exc:
                progress[name] = dict(status="blocked", card=card, reason=str(exc))
            submit(card)
            save(root / "progress.json", progress)
    if set(results) != set(names):
        raise RuntimeError(f"incomplete batch, see {root / 'progress.json'}")
    return {name: results[name] for name in names}
