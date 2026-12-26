"""Offline tests. Never read user credentials or access a runner."""

from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from open_science.cannbench import online
from open_science.cannbench.bundle import BENCHMARK, HARDWARE, RELEASE, pack
from open_science.cannbench.site import Rejected, Site
from open_science.core.files import read, save, sha


def resources(**changes):
    return dict(dict(remaining=10, cost=1, online=1, independent_online=0), **changes)


def test_pinned_source_only():
    payload, meta = pack("Exp")
    assert pack("exp")[0] == payload
    assert meta["sha256"] == sha(payload)
    with ZipFile(BytesIO(payload)) as z:
        assert z.testzip() is None
        assert {
            "build.sh",
            "setup.py",
            "LICENSE",
            "NOTICE.txt",
            "cann_bench/__init__.py",
            "csrc/ops/CMakeLists.txt",
            "csrc/ops/exp/op_kernel/exp_kernel.cpp",
            "csrc/ops/exp/op_plugin/exp_plugin.cpp",
        } <= set(z.namelist())
        assert all(
            not n.startswith("csrc/ops/")
            or n == "csrc/ops/CMakeLists.txt"
            or n.startswith("csrc/ops/exp/")
            for n in z.namelist()
        )
        assert not any(p.endswith((".so", ".whl", ".pt", ".zip")) for p in z.namelist())
        assert b"def exp(" in z.read("cann_bench/__init__.py")
        assert b"dav-3510" in z.read("CMakeLists.txt")
        assert meta["commit"].encode() in z.read("NOTICE.txt")
        assert meta["target_hardware"] == "950dt" and meta["directory"] == "AOA1.0/exp"
    assert pack("SwiGlu")[1]["operator"] == "swi_glu"
    with pytest.raises(ValueError):
        pack("../Exp")


def test_multipart_is_one_private_job():
    api = object.__new__(Site)
    api.scheme = "test-scheme"
    api.request = Mock()
    api.submit("exp", b"payload")
    args, kwargs = api.request.call_args
    assert args == ("submissions",)
    body = kwargs["body"]
    assert b'name="is_private"\r\n\r\ntrue\r\n' in body
    assert b'name="target_hardware"\r\n\r\n950dt\r\n' in body
    assert b'name="selected_operators"\r\n\r\n["exp"]\r\n' in body
    assert b"independent_environment_consent_version" not in body
    api.submit("exp", b"payload", consent=True)
    assert (
        b'name="independent_environment_consent_version"\r\n\r\nv1\r\n'
        in api.request.call_args.kwargs["body"]
    )


@pytest.mark.parametrize(
    "check",
    [resources(remaining=0), resources(online=0), resources(independent_online=1)],
)
def test_block_without_upload(tmp_path, check):
    api = Mock()
    with pytest.raises(ValueError):
        online.send_once(api, tmp_path, {}, b"", check)
    api.submit.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_reject_and_unknown_outcome(tmp_path):
    api = Mock()
    api.submit.side_effect = [Rejected("HTTP 409"), TimeoutError()]
    data = dict(operator="exp", sha256=sha(b"zip"))

    def send():
        online.send_once(api, tmp_path, data, b"zip", resources())

    with pytest.raises(Rejected):
        send()
    assert online.status(api, tmp_path, "exp")["status"] == "rejected"
    with pytest.raises(TimeoutError):
        send()
    with pytest.raises(ValueError, match="已有记录"):
        send()
    assert api.submit.call_count == 2
    assert (tmp_path / "pending.json").is_file()


def test_wait_then_submit_once(monkeypatch, tmp_path):
    api = Mock()
    api.check.side_effect = [resources(online=0), resources(independent_online=1)]
    api.submit.return_value = dict(
        job=dict(id="job_test", status="queued"),
        submission=dict(id="sub_test", is_private=True),
        credits=dict(remaining=9),
    )
    monkeypatch.setattr(online, "PROJECT", tmp_path)
    monkeypatch.setattr(online, "Site", lambda: api)
    monkeypatch.setattr(online.time, "sleep", lambda seconds: None)
    online.main(["Exp", "--send", "--wait-minutes", "1", "--consent"])
    online.main(["Exp", "--send"])
    api.submit.assert_called_once()
    assert api.submit.call_args.kwargs == {"consent": True}
    assert api.check.call_count == 2
    receipt = read(next(tmp_path.rglob("receipt.json")))
    assert receipt["job_id"] == "job_test" and receipt["remaining"] == 9
    assert receipt["independent_consent"] and receipt["target_hardware"] == "950dt"


def test_verified_score_and_job_mismatch(tmp_path):
    api = Mock()
    save(tmp_path / "receipt.json", {"job_id": "job_fake"})
    job = dict(
        id="job_fake",
        is_private=True,
        target_hardware=HARDWARE,
        selected_operators=["exp"],
        benchmark_slug=BENCHMARK,
        benchmark_version=RELEASE,
        case_set="standard",
        job_completed=True,
        has_results=True,
        status="succeeded",
    )
    result = dict(
        passed_cases=20,
        total_cases=20,
        overall_score=55,
        summary=dict(score_valid=True),
        operators=[dict(cases=[dict(case_id="case_1", elapsed_us=3.4)])],
    )
    api.request.side_effect = [
        {"job": job},
        {"results": result},
        {"job": dict(job, target_hardware="910c")},
    ]
    assert online.status(api, tmp_path, "exp")["overall_score"] == 55
    assert read(tmp_path / "cases.json")[0]["elapsed_us"] == 3.4
    with pytest.raises(ValueError, match="不匹配"):
        online.status(api, tmp_path, "exp")


@pytest.mark.parametrize(
    "op", ["GroupedMatmul", "GroupedMatmulSwigluQuant", "LactTttChunk"]
)
def test_950dt_text_archives(op):
    archive, meta = pack(op)
    assert meta["directory"].startswith("AOA/")
    with ZipFile(BytesIO(archive)) as z:
        for name in z.namelist():
            assert b"\x08" not in z.read(name)
        if op == "LactTttChunk":
            assert b"Doxygen" in z.read("NOTICE.txt")


def test_preflight_is_version_and_device_specific():
    api = object.__new__(Site)
    api.scheme = "example"
    benchmark = dict(
        slug=BENCHMARK,
        latest_version=RELEASE,
        accepted_submission_versions=[RELEASE],
        versions=[dict(version=RELEASE, id="bv_test")],
        multi_operators=[
            dict(
                function_name="exp",
                case_count=20,
                baseline_coverage={"950dt": {"available": True}},
            )
        ],
    )
    pool = dict(
        hardware=["950dt", "950pr"],
        online_runner_counts={"950dt": 2, "950pr": 0},
        online_independent_runner_counts={"950dt": 2, "950pr": 0},
    )
    api.request = Mock(
        side_effect=[
            {"benchmarks": [benchmark]},
            {"pools": [pool]},
            {"credits": {"remaining": 10}},
        ]
    )
    assert api.check("exp") == resources(
        remaining=10, online=2, independent_online=2, cases=20
    )
    assert (
        api.request.call_args_list[1].kwargs["query"]["benchmark_version_id"]
        == "bv_test"
    )


def test_first_ten_private_packages_and_source_registration(tmp_path):
    import ast
    import json
    import subprocess

    from open_science.cannbench.bundle import FIRST_TEN, pack_group

    names = [name for group in FIRST_TEN for name in group]
    assert len(FIRST_TEN) == 5 and len(names) == len(set(names)) == 10
    api = object.__new__(Site)
    api.scheme = "example"
    api.request = Mock()
    for group in FIRST_TEN:
        payload, meta = pack_group(group)
        assert meta["operator"].split("+") == list(group)
        assert meta["is_private"] and meta["target_hardware"] == "950dt"
        api.submit(meta["operator"], payload, consent=True)
        body = api.request.call_args.kwargs["body"]
        assert json.dumps(list(group)).encode() in body
        assert b"independent_environment_consent_version" in body
        folder = tmp_path / group[0]
        with ZipFile(BytesIO(payload)) as z:
            assert z.testzip() is None
            assert all(
                not p.startswith(("/", ".")) and ".." not in p.split("/")
                for p in z.namelist()
            )
            tree = ast.parse(z.read("cann_bench/__init__.py"))
            assert [
                f.name for f in tree.body if isinstance(f, ast.FunctionDef)
            ] == list(group)
            z.extractall(folder / "source")
        # Configure the actual discovery macro in a compiler-free CMake project.
        (folder / "CMakeLists.txt").write_text("""
cmake_minimum_required(VERSION 3.16)
project(op_registration NONE)
include(source/cmake/func.cmake)
add_subdirectory(source/csrc)
foreach(var IN ITEMS ALL_KERNEL_SRCS ALL_PLUGIN_SRCS)
    foreach(src IN LISTS ${var})
        if(NOT EXISTS "${src}")
            message(FATAL_ERROR "Missing registered source ${src}")
        endif()
    endforeach()
endforeach()
""")
        subprocess.run(
            ["cmake", "-S", str(folder), "-B", str(folder / "build")], check=True
        )
        lines = (folder / "build/CMakeCache.txt").read_text().splitlines()
        for field in ("ALL_KERNEL_SRCS", "ALL_PLUGIN_SRCS"):
            paths = next(
                line.split("=", 1)[1].split(";")
                for line in lines
                if line.startswith(field + ":INTERNAL=")
            )
            assert {p.split("/ops/")[1].split("/")[0] for p in paths} == set(group)
            assert len(paths) == len(set(paths))
    with pytest.raises(ValueError, match="不一致"):
        pack_group(("exp", "arg_max"))
