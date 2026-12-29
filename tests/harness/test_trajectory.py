import json
import subprocess
import sys

import pytest

from open_science.harness.trajectory import Trace


def rows(trace):
    return [json.loads(s) for s in trace.path.read_text().splitlines()]


def test_visible_events_append(tmp_path):
    stage = tmp_path / "optimization_runs"
    stage.mkdir()
    with (stage / "planning.jsonl").open("w") as log:
        for _ in range(2):
            trace = Trace(log, "glm", ("session-token",))
            trace.write("prompt", content="Authorization: Bearer hidden")
            trace.event(
                json.dumps(
                    dict(
                        type="assistant",
                        message=dict(
                            content=[
                                dict(type="thinking", thinking="private"),
                                dict(
                                    type="tool_use",
                                    id="t",
                                    name="Edit",
                                    input={
                                        "api_key": "sensitive",
                                        "cmd": "session-token",
                                    },
                                ),
                            ]
                        ),
                    )
                ),
                log,
            )
            trace.event(
                json.dumps(
                    dict(
                        type="user",
                        message=dict(
                            content=[
                                dict(
                                    type="tool_result",
                                    tool_use_id="t",
                                    content="success",
                                )
                            ]
                        ),
                    )
                ),
                log,
            )
    assert trace.path == tmp_path / "trajectory/planning.jsonl"
    assert trace.path.stat().st_mode & 0o777 == 0o600
    assert not any(
        s in trace.path.read_text()
        for s in ("session-token", "hidden", "private", "sensitive")
    )
    records = rows(trace)
    assert len({r["call_id"] for r in records}) == 2
    assert [r["seq"] for r in records] == [1, 2, 3] * 2
    assert records[2]["content"][0]["tool_use_id"] == records[1]["content"][0]["id"]


def test_stream_drains_and_records_timeout(tmp_path):
    with (tmp_path / "critic.jsonl").open("w") as log:
        trace = Trace(log, "glm", ())
        with subprocess.Popen(
            [
                sys.executable,
                "-c",
                """import sys,time
print('{"type":"assistant","message":{"content":"saved"}}',flush=True)
sys.stdin.read()
time.sleep(5)""",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                with pytest.raises(subprocess.TimeoutExpired):
                    trace.stream(proc, "x" * 160000, log, 1)
                assert rows(trace)[-1]["content"] == "saved"
            finally:
                proc.kill()
