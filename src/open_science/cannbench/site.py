"""CANNBench HTTPS transport. No redirects, implicit resubmission or credential logs."""

import json
import re
import secrets
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .bundle import BENCHMARK, HARDWARE, RELEASE


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class Rejected(RuntimeError):
    """The server explicitly rejected the request."""


class Site:
    def __init__(self):
        config = Path.home() / ".config/benchsite"
        self.token = (config / "token").read_text().strip()
        self.scheme = (config / "scheme").read_text().strip()
        if not self.token or not self.scheme:
            raise ValueError("请先配置 CANNBench Token 和聚合方案")
        self.http = build_opener(NoRedirect)

    def clean(self, value):
        text = str(value).replace(self.token, "***").replace(self.scheme, "***")
        return re.sub(r"cnb_[\w.-]+", "***", text)

    def request(self, path, *, query=None, body=None, headers=None):
        # Display endpoints occasionally return 503. A POST is never retried.
        for delay in (2, 5, None):
            try:
                return self._request(path, query, body, headers)
            except RuntimeError as exc:
                if (
                    body is not None
                    or delay is None
                    or not str(exc).startswith("HTTP 503 ")
                ):
                    raise
                time.sleep(delay)

    def _request(self, path, query, body, headers):
        url = "https://cannbench.com/api/" + path
        if query:
            url += "?" + urlencode(query)
        req = Request(
            url,
            data=body,
            headers={
                "Authorization": "Bearer " + self.token,
                "Accept": "application/json",
                **(headers or {}),
            },
        )
        try:
            with self.http.open(req, timeout=45) as response:
                return json.load(response)
        except HTTPError as exc:
            try:
                reason = self.clean(json.load(exc).get("detail", ""))[:400]
            except (ValueError, AttributeError):
                reason = "网站未返回 JSON"
            error = (
                Rejected if 400 <= exc.code < 500 and exc.code != 408 else RuntimeError
            )
            raise error(f"HTTP {exc.code} {reason}") from None
        except (URLError, OSError, ValueError) as exc:
            raise RuntimeError(f"请求未取得有效响应 ({type(exc).__name__})") from None

    def credits(self):
        return self.request("submissions/credits")["credits"]["remaining"]

    def check(self, op):
        catalog = self.request("submissions/catalog")
        bench = next((b for b in catalog["benchmarks"] if b["slug"] == BENCHMARK), None)
        if not bench or RELEASE not in bench["accepted_submission_versions"]:
            raise ValueError(f"平台没有开放 {BENCHMARK} {RELEASE} 提交")
        version = next(v["id"] for v in bench["versions"] if v["version"] == RELEASE)
        if bench["latest_version"] != RELEASE:
            bench = self.request(
                f"submissions/benchmarks/{BENCHMARK}", query={"version": RELEASE}
            )["benchmark"]
        names = op.split("+")
        table = {r["function_name"]: r for r in bench["multi_operators"]}
        if len(set(names)) != len(names):
            raise ValueError("不可重复选择同一个算子")
        for name in names:
            if name not in table or not table[name]["baseline_coverage"].get(
                HARDWARE, {}
            ).get("available"):
                raise ValueError(f"{name} 缺少 950DT 评测基线")
        pools = self.request(
            "submissions/runner-pools",
            query={"aggregation_token": self.scheme, "benchmark_version_id": version},
        )["pools"]
        pools = [p for p in pools if HARDWARE in p["hardware"]]
        if not pools:
            raise ValueError("当前聚合方案未提供 950DT 资源池")
        online = sum(p["online_runner_counts"][HARDWARE] for p in pools)
        independent = sum(
            p["online_independent_runner_counts"][HARDWARE] for p in pools
        )
        return dict(
            remaining=self.credits(),
            cost=len(names),
            cases=sum(table[name]["case_count"] for name in names),
            online=online,
            independent_online=independent,
        )

    def submit(self, op, payload, *, consent=False):
        fields = dict(
            source="cli",
            implementation_language="ascendc",
            target_hardware=HARDWARE,
            benchmark_slug=BENCHMARK,
            benchmark_version=RELEASE,
            selected_operators=json.dumps(op.split("+")),
            aggregation_token=self.scheme,
            is_private="true",
            job_tag=f"{HARDWARE}-{op.split('+')[0]}-baseline",
        )
        if consent:
            fields["independent_environment_consent_version"] = "v1"
        boundary = secrets.token_hex(24)
        parts = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
            for k, v in fields.items()
        ]
        parts.extend(
            [
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{HARDWARE}-{op}.zip"\r\nContent-Type: application/zip\r\n\r\n'.encode(),
                payload,
                f"\r\n--{boundary}--\r\n".encode(),
            ]
        )
        return self.request(
            "submissions",
            body=b"".join(parts),
            headers={
                "Content-Type": "multipart/form-data; boundary=" + boundary,
            },
        )
