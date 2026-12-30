"""Shared CLI entry point. All providers use the same staged Linux worker."""

import json
import os
import pwd
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from contextlib import nullcontext, suppress
from pathlib import Path

from open_science import PROJECT
from open_science.core.files import read
from open_science.core.protocols.errors import ComponentError
from open_science.harness import provider

CLAUDE = "cannbot-claude"
CLAUDE_QWEN = "cannbot-qwen38"
CLAUDE_PROFILES = (CLAUDE, CLAUDE_QWEN)
LOCAL = "qwen38"
PLANNER = "qwen38-planning"
GLM = "glm54-planning"
MIXED = (PLANNER, GLM)
MODEL = provider.QWEN_MODEL
CONTEXT = 131072
PROVIDER = {
    "name": "Local Qwen",
    "base_url": "http://127.0.0.1:8000/v1",
    "wire_api": "responses",
}


def profile_for(state):
    if state is None:
        return None
    policy = state.root / "policy.json"
    if not policy.exists():
        return None
    data = read(policy)
    if ("runtime" in data or data.get("profile")) and data.get(
        "runtime"
    ) != runtime_config(data.get("profile")):
        raise ValueError("Agent 运行配置与冻结版本不一致")
    return data.get("profile")


def runtime_config(profile=LOCAL):
    if profile == CLAUDE_QWEN:
        return dict(
            runtime="claude-code",
            model=MODEL,
            provider=dict(base_url=provider.QWEN_URL, wire_api="messages"),
            context=CONTEXT,
            worker="openrsi-agent",
            isolation="landlock",
            authentication="local-relay",
            temperature=0.1,
            max_tokens=8192,
            enable_thinking=False,
        )
    if profile == CLAUDE:
        return dict(
            runtime="claude-code",
            model=provider.GLM_MODEL,
            provider=dict(base_url=provider.CLAUDE_URL, wire_api="messages"),
            effort="medium",
            worker="openrsi-agent",
            isolation="landlock",
            authentication="controller-relay",
        )
    if profile == GLM:
        return dict(
            planning=dict(
                model=provider.GLM_MODEL,
                provider=dict(base_url=provider.GLM_URL, wire_api="responses"),
                effort="medium",
                delivery="inline-v1",
                authentication="controller-relay",
            ),
            other_stages=runtime_config(None),
        )
    if profile == PLANNER:
        local = dict(runtime_config(LOCAL), effort="none", delivery="inline-v1")
        if folder := os.environ.get("OPENRSI_PLANNER_ADAPTER"):
            from open_science.model_rsi.state import alias

            local["adapter"] = alias(Path(folder))
        return dict(planning=local, other_stages=runtime_config(None))
    if profile is None:
        return dict(
            provider="openai",
            worker="openrsi-agent",
            isolation="landlock",
            web_search="disabled",
            authentication="controller-relay",
        )
    return dict(
        provider=PROVIDER,
        context=CONTEXT,
        effort="low",
        worker="openrsi-agent",
        isolation="landlock",
        web_search="disabled",
        headers={"x-local-codex": "1"},
    )


def local_config(config=None):
    config = config or runtime_config()
    return (
        f'model_provider="qwen38_local"\nmodel_context_window={config["context"]}\n'
        f'model_reasoning_effort="{config["effort"]}"\nweb_search="{config["web_search"]}"\n'
        "check_for_update_on_startup=false\n"
        "[features]\nplugins=false\napps=false\n"
        "[model_providers.qwen38_local]\n"
        + "".join(
            f"{key} = {json.dumps(value)}\n"
            for key, value in config["provider"].items()
        )
        + 'http_headers = { "x-local-codex" = "1" }\n'
    )


def stage_models(profile, model):
    check_profile(profile, model)
    planner = provider.GLM_MODEL if profile == GLM else MODEL
    return {
        key: planner if profile in MIXED and key == "planning" else model
        for key in ("planning", "implementation", "compile_fix", "critic", "evolution")
    }


def default_codex_model():
    import tomllib

    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    config = home / "config.toml"
    return tomllib.loads(config.read_text()).get("model") if config.exists() else None


def profile_model(profile, default):
    if profile == CLAUDE:
        return provider.GLM_MODEL
    return MODEL if profile in (LOCAL, CLAUDE_QWEN) else default


def check_profile(profile, model):
    if profile in CLAUDE_PROFILES:
        if model != profile_model(profile, None):
            raise ValueError(f"{profile} requires {profile_model(profile, None)}")
        return
    if profile in MIXED:
        if not model or not model.strip() or model in (MODEL, provider.GLM_MODEL):
            raise ValueError("混合模式需要指定其他阶段使用的 Codex 模型名")
        return
    if profile not in (None, LOCAL) or (profile == LOCAL) != (model == MODEL):
        raise ValueError("本地 Qwen 请同时指定 --profile qwen38 --model Qwen3.8-27B")


def _copy(src, dst):
    if src.is_symlink():
        raise ValueError(f"unexpected stage symlink: {src.name}")
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        dst.chmod(0o755)
        for item in src.iterdir():
            if item.name not in ("__pycache__", ".git", ".codex"):
                _copy(item, dst / item.name)
    elif src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        dst.chmod(0o644)
    else:
        raise ValueError(f"invalid stage input: {src.name}")


def _writeable(path, user):
    if not path.exists():
        path.mkdir(parents=True)
    os.chown(path, user.pw_uid, user.pw_gid)
    path.chmod(0o700 if path.is_dir() else 0o600)


def _export(paths):
    # Only copy regular single-link files. No agent-created directory is traversed.
    changes = {}
    for src, dest in paths:
        if not src.exists() and not src.is_symlink():
            continue
        with os.fdopen(
            os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
        ) as f:
            info = os.fstat(f.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_size > 8 << 20
            ):
                raise ValueError("invalid worker output")
            data = f.read((8 << 20) + 1)
        if dest.is_symlink() or len(data) > 8 << 20:
            raise ValueError("invalid output target")
        changes[dest] = data
    for dest, data in changes.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


def stage_files(root, user, state, action, payload, path, message):
    from open_science.ascendc.contract import SOURCE_SUFFIXES

    copied = {}
    outputs = []
    work = root / "task"
    work.mkdir(mode=0o755)
    work.chmod(0o755)
    source = state.root if state else PROJECT
    for name in ("AGENTS.md", "skills", "prompts", "knowledge", "memory"):
        _copy(source / name, work / name)
    parent = action.get("parent", action["project"])
    planning = action["stage"] == "planning"
    child = None if planning else action.get("child", action["project"])
    for project in (parent, child):
        if project is None:
            continue
        target = work / project.name
        target.mkdir()
        target.chmod(0o755)
        copied[str(project)] = str(target)
        for name in (
            "op_host",
            "op_kernel",
            "strategy",
            "cannbench.json",
            "workspace.json",
        ):
            if (project / name).exists():
                _copy(project / name, target / name)
    dest = child or parent
    stage = work / dest.name / "strategy"
    stage.mkdir(exist_ok=True)
    stage.chmod(0o755)
    if planning:
        # The proposal validator creates a private temporary subdirectory here.
        _writeable(stage, user)
    names = ("proposal.json", "planning.json") if planning else ("implementation.json",)
    for name in names:
        file = stage / name
        if file.exists() or not planning:
            file.touch()
            _writeable(file, user)
        outputs.append((file, dest / "strategy" / name))
    if child:
        for file in (work / child.name / "op_kernel").rglob("*"):
            if file.is_file() and file.suffix.lower() in SOURCE_SUFFIXES:
                _writeable(file, user)
                outputs.append((file, child / file.relative_to(work / child.name)))
    for key in ("device", "bottleneck_report", "performance_report"):
        if payload.get(key):
            src = Path(payload[key])
            _copy(src, work / src.name)
            copied[str(src)] = str(work / src.name)
    for i, sdk in enumerate(payload.get("sdk_include_roots", [])):
        _copy(Path(sdk), work / f"sdk-{i}")
        copied[sdk] = str(work / f"sdk-{i}")
    copied[str(path)] = str(work / "input.json")
    copied[str(source)] = str(work)
    copied[sys.executable] = "/usr/bin/python3"
    raw = json.dumps(payload, ensure_ascii=False)
    for old, new in sorted(copied.items(), key=lambda pair: -len(pair[0])):
        message = message.replace(old, new)
        raw = raw.replace(old, new)
    (work / "input.json").write_text(raw)
    (work / "input.json").chmod(0o644)
    message += "\n输入路径均以本次副本为准。"
    message += (
        " 仅在 strategy 目录创建或更新 proposal.json 和必要的 planning.json。"
        if planning
        else " 仅可原地更新已有的 Kernel 源文件和 implementation.json，不可重命名。"
    )
    return stage if planning else work / child.name, message, outputs


def run(
    state, *, cwd, message, log, output=None, schema=None, timeout=None, stage=None
):
    model = state.model if state else None
    profile = profile_for(state)
    role = stage[0]["stage"] if stage else ("evolution" if schema else "critic")
    model = stage_models(profile, model)[role]
    if profile in CLAUDE_PROFILES:
        from . import claude

        return claude.run(state, model, message, log, output, schema, timeout, stage)
    backend = (
        nullcontext((local_config(), {})) if model == MODEL else provider.relay(model)
    )
    if role == "planning" and profile in MIXED:
        from . import planning_packet

        config = read(state.root / "policy.json")["runtime"]["planning"]
        model = config.get("adapter", model)
        payload = stage[1]
        answer = Path(log.name).parent / "planning.answer.txt"
        message = planning_packet.prompt(state.root, payload, answer)
        answer.unlink(missing_ok=True)
        result = _invoke(
            state,
            model,
            provider.relay(model, glm=True)
            if profile == GLM
            else provider.relay(
                model,
                local_planner=dict(
                    config, schema=planning_packet.response_schema(payload)
                ),
            ),
            message,
            log,
            answer,
            None,
            timeout,
            None,
        )
        if not result.returncode and answer.is_file():
            planning_packet.unpack(
                answer, Path(payload["project"]), payload["source_fingerprint"]
            )
        return result
    return _invoke(state, model, backend, message, log, output, schema, timeout, stage)


def local_chat(message, log, output, port=8000, context=CONTEXT):
    """Standalone deployment smoke test, with the same worker as RSI."""
    if not 0 < port < 65536 or context <= 0:
        raise ValueError("invalid local endpoint or context")
    config = runtime_config()
    config.update(
        context=context, provider=dict(PROVIDER, base_url=f"http://127.0.0.1:{port}/v1")
    )
    return _invoke(
        None,
        MODEL,
        nullcontext((local_config(config), {})),
        message,
        log,
        output,
        None,
        180,
        None,
    )


def _invoke(
    state,
    model,
    backend,
    message,
    log,
    output,
    schema,
    timeout,
    stage,
    *,
    claude_args=None,
):
    args = [
        "-c",
        'approval_policy="never"',
        "--ephemeral",
        "--skip-git-repo-check",
        "--json",
    ]
    if model:
        args += ["--model", model]
    policy = "source" if stage else "response"
    if not stage and output is None:
        raise ValueError("missing response destination")
    try:
        user = worker_user(CLAUDE) if claude_args else worker_user()
    except ValueError as exc:
        raise ComponentError(str(exc), category="agent_config", fatal=True) from exc
    with (
        backend as (config, auth),
        tempfile.TemporaryDirectory(prefix="openrsi-", dir="/tmp") as tmp,
    ):
        root = Path(tmp)
        os.chown(root, 0, user.pw_gid)
        root.chmod(0o750)
        home = root / "home"
        _writeable(home, user)
        _writeable(home / "tmp", user)
        if stage:
            cwd, message, outputs = stage_files(root, user, state, *stage, message)
        else:
            cwd = root
            outputs = [(home / "answer", output)]
            args += ["--output-last-message", str(home / "answer")]
            if schema:
                _copy(schema, root / "schema.json")
                args += ["--output-schema", str(root / "schema.json")]
        if claude_args:
            args = claude_args
            policy = "claude"
            auth.update(
                CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
                DISABLE_AUTOUPDATER="1",
                CLAUDE_CONFIG_DIR=str(home / ".claude"),
            )
        else:
            _writeable(home / ".codex", user)
            config += '\n[analytics]\nenabled=false\n[shell_environment_policy]\nexclude=["OPENRSI_SESSION"]\n'
            if not stage:
                args += ["-c", "features.shell_tool=false"]
            (home / ".codex/config.toml").write_text(config)
            (home / ".codex/config.toml").chmod(0o644)
        env = dict(
            **auth,
            HOME=str(home),
            CODEX_HOME=str(home / ".codex"),
            TMPDIR=str(home / "tmp"),
            PATH="/opt/openrsi-agent/bin:/usr/bin:/bin",
            USER=user.pw_name,
            LANG="C.UTF-8",
            GIT_ALLOW_PROTOCOL="file",
            SHELL="/bin/bash",
            PYTHONDONTWRITEBYTECODE="1",
        )
        # A fresh interpreter drops privileges before running the Landlock helper.
        worker = Path(__file__).with_name("worker_linux.py").read_text()
        if claude_args:
            from .trajectory import Trace

            trace = Trace(
                log,
                model,
                (
                    auth["ANTHROPIC_AUTH_TOKEN"],
                    provider.glm_key() if model == provider.GLM_MODEL else None,
                ),
            )
            before = {
                dst: dst.read_text(errors="replace")
                for _, dst in outputs
                if stage and "op_kernel" in dst.parts
            }
        with subprocess.Popen(
            [
                "/usr/bin/python3",
                "-I",
                "-c",
                worker,
                str(root),
                policy,
                *args,
                *([] if claude_args else ["-"]),
            ],
            user=user.pw_uid,
            group=user.pw_gid,
            extra_groups=(),
            env=env,
            cwd=cwd,
            stdin=subprocess.PIPE,
            text=True,
            stdout=subprocess.PIPE if claude_args else log,
            stderr=subprocess.PIPE if claude_args else subprocess.STDOUT,
            start_new_session=True,
        ) as proc:
            try:
                if claude_args:
                    response = trace.stream(proc, message, log, timeout or 1800)
                else:
                    proc.communicate(message, timeout=timeout or 1800)
            except BaseException as exc:
                if claude_args:
                    trace.write("interrupted", error=type(exc).__name__)
                raise
            finally:
                # A tool must not outlive its stage or race the export.
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
        if not proc.returncode and not claude_args:
            _export(outputs)
        elif claude_args:
            from .claude import finish

            finish(
                proc,
                log,
                output,
                outputs if stage else [],
                auth["ANTHROPIC_AUTH_TOKEN"],
                response,
            )
            if not proc.returncode:
                trace.edits(before)
            trace.write("exit", returncode=proc.returncode)
        return proc


def raise_if_config(log, stage, usage=None):
    """Classify failed calls only. Recovered warnings are not operator evidence."""
    text = log.read_text(errors="replace")
    for marker, cause, remedy in (
        (
            "bwrap: No permissions to create new namespace",
            "namespace",
            "检查 Bubblewrap 或选择已配置的低权限执行环境",
        ),
        ("failed to spawn code-mode host", "worker", "重新运行 deploy/setup_agent.sh"),
        ("worker_linux.py", "worker", "核对低权限账号、Landlock 和执行文件"),
        ("Failed to connect", "endpoint", "检查模型端口和服务就绪状态"),
        ("Connection refused", "endpoint", "检查模型端口和服务就绪状态"),
        ("403 Forbidden", "authentication", "检查模型授权与主控登录"),
        ("401 Unauthorized", "authentication", "核对所选 Provider 的认证方式"),
        ("context_length_exceeded", "context", "检查上下文预算和输入长度"),
        ("Error loading config", "profile", "检查冻结的模型配置"),
    ):
        if marker in text:
            raise ComponentError(
                f"{stage} / {cause} · {remedy}，见 {log}",
                category="agent_config",
                details=cause,
                fatal=True,
                usage=usage,
            )


def worker_user(profile=None):
    if os.geteuid() != 0 or not all(
        os.access(Path("/opt/openrsi-agent/bin") / binary, os.X_OK)
        for binary in (
            ("claude",)
            if profile in CLAUDE_PROFILES
            else ("codex", "codex-code-mode-host", "rg")
        )
    ):
        raise ValueError(
            "所有模型均需要主控切换到低权限账号，请先检查 deploy/setup_agent.sh"
        )
    try:
        user = pwd.getpwnam("openrsi-agent")
    except KeyError as exc:
        raise ValueError(
            "缺少 openrsi-agent 账号，请先执行 deploy/setup_agent.sh"
        ) from exc
    if not user.pw_uid or not user.pw_gid or user.pw_shell != "/usr/sbin/nologin":
        raise ValueError("低权限执行账号配置无效")
    return user


def preflight(profile):
    """No model generation and no NPU traffic."""
    if profile == GLM:
        cloud = preflight(None)
        provider.glm_key()
        return dict(
            cloud,
            profile=profile,
            planning=runtime_config(profile)["planning"],
            stage_models=stage_models(profile, cloud["model"] or "指定的 Codex 模型"),
        )
    if profile == PLANNER:
        cloud = preflight(None)
        local = preflight(LOCAL)
        if alias := runtime_config(PLANNER)["planning"].get("adapter"):
            from open_science.model_rsi.state import verify

            folder = Path(os.environ["OPENRSI_PLANNER_ADAPTER"])
            verify(folder, read(folder / "model-state.json")["base"])
            if alias not in {m["id"] for m in local_models()}:
                raise ValueError("本地服务未加载指定的规划 LoRA")
            local["adapter"] = alias
        return dict(
            cloud,
            profile=profile,
            planning=local,
            stage_models=stage_models(profile, cloud["model"] or "指定的 Codex 模型"),
        )
    check_profile(profile, profile_model(profile, None))
    user = worker_user(profile) if profile in CLAUDE_PROFILES else worker_user()
    worker = Path(__file__).with_name("worker_linux.py").read_text()
    with tempfile.TemporaryDirectory(prefix="openrsi-check-", dir="/tmp") as tmp:
        os.chown(tmp, 0, user.pw_gid)
        os.chmod(tmp, 0o750)
        check = subprocess.run(
            [
                "/usr/bin/python3",
                "-I",
                "-c",
                worker,
                tmp,
                "claude-check" if profile in CLAUDE_PROFILES else "check",
            ],
            user=user.pw_uid,
            group=user.pw_gid,
            extra_groups=(),
            cwd=tmp,
            env={"PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            timeout=10,
        )
        if check.returncode:
            raise ValueError("低权限执行自检失败 " + check.stderr[-300:])
    result = dict(
        profile=profile or "codex",
        worker=user.pw_name,
        uid=user.pw_uid,
        isolation="Landlock",
        status="ready",
    )
    if profile == CLAUDE:
        provider.glm_key()
        return dict(
            result,
            **runtime_config(profile),
            version=check.stdout.strip(),
            stage_models=stage_models(profile, provider.GLM_MODEL),
        )
    if profile is None:
        settings, _, _ = provider.account()
        return dict(result, model=settings.get("model"), authentication="configured")
    models = local_models()
    if not any(
        m.get("id") == MODEL and m.get("max_model_len", 0) >= CONTEXT for m in models
    ):
        raise ValueError("未找到满足 128K 窗口要求的本地 Qwen 服务")
    if profile == CLAUDE_QWEN:
        return dict(
            result,
            **runtime_config(profile),
            version=check.stdout.strip(),
            stage_models=stage_models(profile, MODEL),
        )
    return dict(result, model=MODEL, context=CONTEXT, endpoint=PROVIDER["base_url"])


def local_models():
    from urllib.request import ProxyHandler, build_opener

    with build_opener(ProxyHandler({})).open(
        PROVIDER["base_url"] + "/models", timeout=5
    ) as stream:
        return json.load(stream)["data"]
