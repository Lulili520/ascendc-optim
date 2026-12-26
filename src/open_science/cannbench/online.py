"""Separate, explicit, private online submission. Local optimization never calls it."""

import argparse
import fcntl
import json
import re
import subprocess
import sys
import time

from open_science import PROJECT
from open_science.core.files import now, read, save

from .bundle import BENCHMARK, FIRST_TEN, HARDWARE, RELEASE, pack_group
from .site import Rejected, Site


def show(data):
    print(json.dumps(data, ensure_ascii=False, indent=2), flush=True)


def status(site, folder, op):
    path = folder / "receipt.json"
    if not path.exists():
        if (folder / "pending.json").exists():
            raise ValueError("上传结果待确认，请在网站工作区核对，勿重复提交")
        if (folder / "rejection.json").exists():
            return {"status": "rejected", **read(folder / "rejection.json")}
        raise ValueError("暂无受理回执，请在网站工作区核对任务")
    receipt = read(path)
    job_id = receipt["job_id"]
    if not re.fullmatch(r"job_[a-zA-Z0-9_-]+", job_id):
        raise ValueError("任务 ID 无效")
    job = site.request(f"jobs/{job_id}", query={"detail": "summary"})["job"]
    if not (
        job["id"] == job_id
        and job["is_private"] is True
        and job["target_hardware"] == HARDWARE
        and sorted(job["selected_operators"]) == sorted(op.split("+"))
        and job["benchmark_slug"] == BENCHMARK
        and job["benchmark_version"] == RELEASE
        and job["case_set"] == "standard"
    ):
        raise ValueError("平台任务与私有评测回执不匹配")
    data = {
        key: job.get(key)
        for key in (
            "id",
            "status",
            "job_completed",
            "target_hardware",
            "selected_operators",
            "is_private",
            "case_set",
            "result_score",
            "passed_cases",
            "total_cases",
            "finished_at",
            "failure_kind",
        )
    }
    data["checked_at"] = now()
    data["predicted_claim_at"] = (job.get("queue_eta") or {}).get("predicted_claim_at")
    if job.get("error_message"):
        data["error_message"] = site.clean(job["error_message"])[:500]
    if job.get("job_completed") and (
        job.get("has_results") or job.get("has_result_details")
    ):
        result = site.request(f"jobs/{job_id}/results")["results"]
        data.update(
            {
                key: result.get(key)
                for key in ("passed_cases", "total_cases", "overall_score")
            }
        )
        data["score_valid"] = result.get("summary", {}).get("score_valid")
        cases = [
            dict(
                operator=row.get("operator_name")
                or row.get("operator")
                or row.get("name"),
                **{
                    key: c.get(key)
                    for key in (
                        "case_id",
                        "elapsed_us",
                        "baseline_perf_us",
                        "t_hw_us",
                        "speedup",
                        "perf_score",
                    )
                },
            )
            for row in result.get("operators", [])
            for c in row.get("cases", [])
        ]
        save(folder / "cases.json", cases)
    save(folder / "status.json", data)
    return data


def send_once(site, folder, meta, payload, check, *, consent=False):
    if check["remaining"] < check["cost"]:
        raise ValueError("可用额度不足")
    if not check["online"]:
        raise ValueError("当前聚合方案下 950DT 在线数为 0，未上传")
    if not consent and check["online"] <= check["independent_online"]:
        raise ValueError("仅有独立环境，尚未获得 950DT 独立环境授权，未上传")
    pending = folder / "pending.json"
    if pending.exists() or (folder / "receipt.json").exists():
        raise ValueError("本次提交已有记录，请核对网站任务，避免重复扣费")
    save(
        pending,
        dict(started_at=now(), sha256=meta["sha256"], remaining=check["remaining"]),
    )
    try:
        answer = site.submit(meta["operator"], payload, consent=consent)
    except Rejected as error:
        save(
            folder / "rejection.json",
            dict(time=now(), reason=str(error), sha256=meta["sha256"]),
        )
        pending.unlink()
        raise
    job = answer.get("job") or {}
    submission = answer.get("submission") or {}
    job_id = job.get("id") or answer.get("job_id")
    if not job_id:
        raise RuntimeError("请求已发送，未收到任务 ID，请在网站工作区核对")
    receipt = dict(
        time=now(),
        target_hardware=HARDWARE,
        operator=meta["operator"],
        selected_operators=meta["operator"].split("+"),
        independent_consent=consent,
        sha256=meta["sha256"],
        job_id=job_id,
        submission_id=submission.get("id") or answer.get("submission_id"),
        status=job.get("status") or submission.get("status"),
        is_private=submission.get("is_private", job.get("is_private")),
        remaining=(answer.get("credits") or {}).get("remaining"),
        url=f"https://cannbench.com/workspace/jobs/{job_id}",
    )
    save(folder / "receipt.json", receipt)
    pending.unlink()
    if receipt["is_private"] is False:
        raise RuntimeError("网站回执的可见性与私有请求不符，请立即核对工作区")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="./submit.sh", description="950DT 私有标准集评测，默认仅离线打包"
    )
    parser.add_argument("operator", nargs="?", help="默认 Exp")
    parser.add_argument(
        "--first-ten",
        action="store_true",
        help="前 10 题，5 个兼容包，全部受理预计共 10 份额度",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="查询平台、额度和在线资源，不上传"
    )
    mode.add_argument(
        "--send", action="store_true", help="提交私有评测，每个算子预计 1 份额度"
    )
    mode.add_argument(
        "--status", action="store_true", help="查询已受理的任务和分数，不重复提交"
    )
    parser.add_argument(
        "--wait-minutes",
        type=int,
        default=0,
        help="配合 --send 等待设备上线，默认不等待",
    )
    parser.add_argument(
        "--consent",
        action="store_true",
        help="明确同意把本次源码交给第三方独立环境执行",
    )
    args = parser.parse_args(argv)
    if args.consent and not args.send:
        parser.error("--consent 仅与 --send 一起使用")
    if args.wait_minutes < 0 or (args.wait_minutes and not args.send):
        parser.error("--wait-minutes 需要 --send 和非负分钟数")
    if args.first_ten and args.operator:
        parser.error("--first-ten 和单个算子不能同时选择")
    groups = FIRST_TEN if args.first_ten else [(args.operator or "Exp",)]
    packages = [pack_group(group) for group in groups]
    root = PROJECT / "runs" / "submissions" / HARDWARE / RELEASE
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".batch.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for payload, meta in packages:
            process(args, root, payload, meta)


def process(args, root, payload, meta):
    op = meta["operator"]
    folder = root / op / meta["sha256"][:16]
    folder.mkdir(parents=True, exist_ok=True)
    if args.status:
        show(status(Site(), folder, op))
        return
    archive = folder / f"{HARDWARE}-{op}.zip"
    archive.write_bytes(payload)
    save(folder / "manifest.json", meta)
    show(
        dict(
            package=str(archive.relative_to(PROJECT)),
            operator=op,
            sha256=meta["sha256"],
            is_private=True,
        )
    )
    if not (args.send or args.check):
        return
    if args.send and (folder / "receipt.json").exists():
        print("当前包已经受理，复用回执。")
        show(read(folder / "receipt.json"))
        return
    if args.send and (folder / "pending.json").exists():
        raise ValueError("上传结果待确认，请在网站工作区核对，勿重复提交")
    site = Site()
    deadline = time.monotonic() + args.wait_minutes * 60
    while True:
        check = site.check(op)
        save(folder / "preflight.json", dict(checked_at=now(), **check))
        show(check)
        left = deadline - time.monotonic()
        if check["online"] or check["remaining"] < check["cost"] or left <= 0:
            break
        print("等待 950DT 上线，仅轮询资源和额度。", flush=True)
        time.sleep(min(60, left))
    if args.send:
        show(send_once(site, folder, meta, payload, check, consent=args.consent))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"950DT 提交工具出错，{error}")
    except (KeyError, TypeError, AttributeError, StopIteration):
        sys.exit("平台响应或源码清单格式有变化，请核对网站工作区和本地记录。")
