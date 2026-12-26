"""Run one isolated 910B compatibility baseline through the stock device stages."""

import fcntl
import shutil
import sys
from pathlib import Path

from open_science.ascendc import contract as c
from open_science.ascendc.npu import stage, timing, worker


def main(root, name, card, cases):
    with stage.LOCK.open("a+") as shared:
        fcntl.flock(shared, fcntl.LOCK_SH)
        stage.LOCK = stage.LOCK.with_name(f"device_validation.npu{card}.lock")
        meta, hw = worker.probe(
            dict(
                operator=name,
                case=cases[0],
                logical_device={6: 4, 13: 5, 14: 6, 15: 7}[card],
                baseline=True,
                provider="aoa" if name == "NMS" else "auto",
            )
        )
        assert (
            hw["identity"]["physical_npu"] == card
            and meta["runtime"]["soc"] == "Ascend910B2C"
        )
        c.write(root / "hardware.json", hw)
        with stage.Session() as session:
            for case in cases:
                m = c.spec(c.entry(name), case, meta["runtime"], meta["provider"])
                folder = root / f"case_{case}"
                seed = folder / "original" / f"{name}_0"
                c.prepare(seed, m)
                project = folder / "port" / f"{name}_0"
                shutil.copytree(seed, project)
                files = []
                for path in (root / name).rglob("*"):
                    if not path.is_file():
                        continue
                    dst = project / "op_kernel" / path.relative_to(root / name)
                    if (
                        path.suffix not in c.SOURCE_SUFFIXES
                        or not dst.is_file()
                        or dst.is_symlink()
                    ):
                        raise ValueError(dst)
                    shutil.copyfile(path, dst)
                    files.append(str(path.relative_to(root / name)))
                assert files or name == "LSTM"
                c.check_plugin(project, m)
                fp = c.fingerprint(project)
                assert (fp != c.fingerprint(seed)) == bool(files)
                c.write(
                    project / "strategy/implementation.json",
                    dict(
                        operator=name,
                        stage="compatibility",
                        original=c.fingerprint(seed),
                        source_fingerprint=fp,
                        files=files,
                    ),
                )
                print("start", name, case, fp, flush=True)
                for phase, verify in [
                    ("precision", stage.precision_ok),
                    ("performance", timing.latency),
                ]:
                    if stage.run(phase, project, 1, session) or not verify(project):
                        print("failed", phase, case, flush=True)
                        return 1
                lat = c.read(project / "performance/latency.json")
                assert (
                    lat["source_fingerprint"] == fp
                    and lat["measurement_id"] == c.digest(m)
                    and c.evidence_hash(project) == lat["evidence_sha256"]
                )
                print("PASS", case, lat["elapsed_us"], flush=True)
                (project / "precision/inputs.pt").unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(
        main(
            Path(__file__).resolve().parent,
            sys.argv[1],
            int(sys.argv[2]),
            list(map(int, sys.argv[3:])),
        )
    )
