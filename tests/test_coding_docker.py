"""Coding-agent Docker setup and per-run shell ownership."""

from __future__ import annotations

import asyncio

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from paf.capabilities._sandbox._coding import (
    CodingDockerExecutor,
    _node_modules_mounts,
    _reap_stale_environments,
)
from paf.capabilities._sandbox._protocol import ExecResult
from paf.capabilities.shell import Shell
from paf.capabilities.shell._toolset import ShellToolset


@pytest.fixture(autouse=True)
def _avoid_global_reaping(monkeypatch):
    async def noop():
        return None

    monkeypatch.setattr("paf.capabilities._sandbox._coding._reap_once", noop)
    monkeypatch.setattr(
        "paf.capabilities._sandbox._coding._reap_stale_environments", lambda: None
    )


def test_coding_executor_prepares_once_and_uses_offline_containers(
    tmp_path, monkeypatch
):
    calls = []

    class FakeDocker:
        def __init__(self, **kwargs):
            self.options = kwargs

        async def run(self, command, *, cwd, env, timeout):
            calls.append((self.options, command, cwd, env, timeout))
            return ExecResult(stdout="ok", stderr="", exit_code=0)

        async def close(self):
            pass

    monkeypatch.setattr("paf.capabilities._sandbox._coding.DockerExecutor", FakeDocker)
    monkeypatch.setattr(
        "paf.capabilities._sandbox._coding.docker_available", lambda: True
    )

    async def scenario():
        ex = CodingDockerExecutor(setup_command="prepare", exclude=[".env"])
        await ex.run("first", cwd=tmp_path, env={"SECRET": "host-secret"}, timeout=10)
        env_root = ex._directory
        assert env_root is not None and env_root.exists()
        await ex.run("second", cwd=tmp_path, env=None, timeout=20)
        assert [call[0]["network"] for call in calls] == ["bridge", "none", "none"]
        assert calls[0][0]["workspace_readonly"] is True
        assert calls[1][0]["workspace_readonly"] is False
        assert all(call[2] == tmp_path and call[3] is None for call in calls)
        assert all("host-secret" not in call[1] for call in calls)
        assert calls[0][0]["extra_mounts"] == calls[1][0]["extra_mounts"]
        assert "UV_CACHE_DIR=/paf-coding/uv-cache" in calls[0][1]
        assert "UV_CACHE_DIR=/paf-coding/uv-cache" in calls[1][1]
        assert "UV_OFFLINE=1" in calls[1][1]
        with pytest.raises(OSError, match="root cannot change"):
            await ex.run("true", cwd=tmp_path / "elsewhere", env=None, timeout=10)
        await ex.close()
        assert not env_root.exists()

    asyncio.run(scenario())


def test_setup_built_node_modules_are_mounted_for_offline_commands(
    tmp_path, monkeypatch
):
    project = tmp_path / "project"
    (project / "frontend").mkdir(parents=True)
    calls = []

    class FakeDocker:
        def __init__(self, **kwargs):
            self.options = kwargs

        async def run(self, command, *, cwd, env, timeout):
            calls.append(self.options)
            if self.options["network"] == "bridge":  # setup installs into the env
                env_dir = self.options["extra_mounts"][0][0]
                (env_dir / "js" / "frontend" / "node_modules" / "next").mkdir(
                    parents=True
                )
            return ExecResult(stdout="ok", stderr="", exit_code=0)

        async def close(self):
            pass

    monkeypatch.setattr("paf.capabilities._sandbox._coding.DockerExecutor", FakeDocker)
    monkeypatch.setattr(
        "paf.capabilities._sandbox._coding.docker_available", lambda: True
    )

    async def scenario():
        ex = CodingDockerExecutor(setup_command="paf-prepare")
        await ex.run("pnpm test", cwd=project, env=None, timeout=10)
        env_dir = ex._directory
        assert env_dir is not None
        assert calls[0]["extra_mounts"] == ((env_dir, "/paf-coding"),)
        assert calls[1]["extra_mounts"] == (
            (env_dir, "/paf-coding"),
            (
                env_dir / "js" / "frontend" / "node_modules",
                "/workspace/frontend/node_modules",
            ),
        )
        await ex.close()

    asyncio.run(scenario())
    # The mount point exists on the host, made by this user rather than by Docker.
    assert (project / "frontend" / "node_modules").is_dir()


def test_node_modules_mounts_skip_unsafe_or_missing_targets(tmp_path):
    env_dir, project = tmp_path / "env", tmp_path / "project"
    for rel in ("", "web", "packages/ui", "gone", "linked"):
        (env_dir / "js" / rel / "node_modules" / "pkg" / "node_modules").mkdir(
            parents=True
        )
    for rel in ("web", "packages/ui"):
        (project / rel).mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    (project / "linked").symlink_to(tmp_path / "outside")
    (project / "web" / "node_modules").write_text("not a directory")

    mounts = _node_modules_mounts(env_dir, project.resolve())

    # Root and a workspace member; never a nested node_modules, a project path
    # that is missing or a symlink, or a target that is a file.
    assert sorted(target for _host, target in mounts) == [
        "/workspace/node_modules",
        "/workspace/packages/ui/node_modules",
    ]
    assert not (project / "gone").exists()
    assert not (tmp_path / "outside" / "node_modules").exists()


def test_coding_setup_failure_does_not_run_child_command(tmp_path, monkeypatch):
    calls = []

    class FakeDocker:
        def __init__(self, **kwargs):
            self.options = kwargs

        async def run(self, command, *, cwd, env, timeout):
            calls.append((self.options, command))
            return ExecResult(stdout="", stderr="missing dependency", exit_code=1)

    monkeypatch.setattr("paf.capabilities._sandbox._coding.DockerExecutor", FakeDocker)
    monkeypatch.setattr(
        "paf.capabilities._sandbox._coding.docker_available", lambda: True
    )

    async def scenario():
        ex = CodingDockerExecutor()
        first = await ex.run("child command", cwd=tmp_path, env=None, timeout=10)
        second = await ex.run("another", cwd=tmp_path, env=None, timeout=10)
        return ex, first, second

    ex, first, second = asyncio.run(scenario())
    # A result, not an exception: the shell tool would turn OSError into a model
    # retry, and the retries would rerun setup until the run aborted.
    assert first.exit_code == 1 and not first.timed_out
    assert first.stderr.startswith("[sandbox] Your command did not run.")
    assert "missing dependency" in first.stderr and "uv lock" in first.stderr
    assert second.stderr == first.stderr
    # Setup ran once, online; neither child command ran.
    assert len(calls) == 1 and calls[0][0]["network"] == "bridge"
    assert ex._directory is None


def test_coding_setup_timeout_is_reported(tmp_path, monkeypatch):
    class FakeDocker:
        def __init__(self, **kwargs):
            pass

        async def run(self, command, *, cwd, env, timeout):
            return ExecResult(stdout="", stderr="", exit_code=124, timed_out=True)

    monkeypatch.setattr("paf.capabilities._sandbox._coding.DockerExecutor", FakeDocker)
    monkeypatch.setattr(
        "paf.capabilities._sandbox._coding.docker_available", lambda: True
    )

    async def scenario():
        ex = CodingDockerExecutor(setup_timeout=7)
        return await ex.run("pytest", cwd=tmp_path, env=None, timeout=10)

    result = asyncio.run(scenario())
    assert "timed out after 7s" in result.stderr


def test_shell_tool_returns_setup_failure_to_the_model(tmp_path, monkeypatch):
    class FakeDocker:
        def __init__(self, **kwargs):
            pass

        async def run(self, command, *, cwd, env, timeout):
            return ExecResult(
                stdout="", stderr="error: the lockfile needs updating", exit_code=2
            )

    monkeypatch.setattr("paf.capabilities._sandbox._coding.DockerExecutor", FakeDocker)
    monkeypatch.setattr(
        "paf.capabilities._sandbox._coding.docker_available", lambda: True
    )
    shell = Shell(
        cwd=tmp_path, background_commands=False, executor=CodingDockerExecutor()
    )
    output = asyncio.run(shell.get_toolset().run_command("uv run pytest"))
    assert "[sandbox] Your command did not run." in output
    assert "the lockfile needs updating" in output
    assert "[exit code: 1]" in output


def test_reaper_removes_only_marked_environment_with_dead_owner(tmp_path, monkeypatch):
    import os

    dead = tmp_path / "paf-coding-dead"
    alive = tmp_path / "paf-coding-alive"
    unrelated = tmp_path / "paf-coding-unmarked"
    for path in (dead, alive, unrelated):
        path.mkdir()
    (dead / ".paf-coding-owner").write_text("999999999")
    (alive / ".paf-coding-owner").write_text(str(os.getpid()))
    monkeypatch.setattr(
        "paf.capabilities._sandbox._coding.tempfile.gettempdir", lambda: str(tmp_path)
    )
    monkeypatch.setattr(
        "paf.capabilities._sandbox._coding.subprocess.run",
        lambda *args, **kwargs: type("Result", (), {"stdout": ""})(),
    )
    _reap_stale_environments()
    assert not dead.exists()
    assert alive.exists() and unrelated.exists()


def test_foreground_only_toolset_uses_distinct_run_owned_executors(tmp_path):
    created = []

    class FakeExecutor:
        closed = False

        async def close(self):
            self.closed = True

    def factory():
        ex = FakeExecutor()
        created.append(ex)
        return ex

    async def scenario():
        shell = Shell(cwd=tmp_path, background_commands=False, executor_factory=factory)
        toolset = shell.get_toolset()
        assert set(toolset.tools) == {"run_command"}
        assert toolset._bg_queue is None
        first = await toolset.for_run(None)
        second = await toolset.for_run(None)
        assert isinstance(first, ShellToolset) and isinstance(second, ShellToolset)
        assert first._executor is not second._executor
        await first.__aexit__(None, None, None)
        assert created[0].closed and not created[1].closed
        await second.__aexit__(None, None, None)
        assert created[1].closed

    asyncio.run(scenario())


def test_agent_run_closes_its_executor(tmp_path):
    created = []

    class FakeExecutor:
        closed = False

        async def run(self, command, *, cwd, env, timeout):
            return ExecResult(stdout="hello", stderr="", exit_code=0)

        async def close(self):
            self.closed = True

    def factory():
        ex = FakeExecutor()
        created.append(ex)
        return ex

    calls = [True, True]

    def respond(messages, info):
        if calls:
            calls.pop()
            return ModelResponse(
                parts=[ToolCallPart("run_command", {"command": "echo hello"})]
            )
        return ModelResponse(parts=[TextPart("done")])

    async def scenario():
        agent = Agent(
            FunctionModel(respond),
            capabilities=[
                Shell(cwd=tmp_path, background_commands=False, executor_factory=factory)
            ],
        )
        result = await agent.run("test")
        assert result.output == "done"
        assert len(created) == 1 and created[0].closed

    asyncio.run(scenario())


def test_hardlink_outside_workspace_is_not_a_visible_alias(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    secret = root / ".env"
    secret.write_text("secret")
    (tmp_path / "external").hardlink_to(secret)
    from paf.capabilities._sandbox._docker import _reject_hardlinked_exclusions

    _reject_hardlinked_exclusions([secret], root)


def test_explicitly_excluded_tree_is_not_walked_for_more_overlays(tmp_path):
    from paf.capabilities._sandbox._docker import find_excluded

    subtree = tmp_path / "data" / "snapshots"
    subtree.mkdir(parents=True)
    (subtree / ".env").write_text("secret")
    assert find_excluded(tmp_path, [".env", "data/snapshots"]) == [subtree]


def test_codebase_map_denies_secrets_and_virtualenv_reads(tmp_path, monkeypatch):
    from paf.capabilities.codebase_map._toolset import CodebaseMapToolset

    (tmp_path / ".env").write_text("secret")
    (tmp_path / "alias.txt").symlink_to(tmp_path / ".env")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "private.py").write_text("secret")
    toolset = CodebaseMapToolset(scan_root=tmp_path)
    monkeypatch.setattr(toolset, "_ensure_fresh", lambda: None)
    assert toolset.read_block(".env") is None
    assert toolset.read_block("alias.txt") is None
    assert toolset.read_block(".venv/private.py") is None


def test_coding_spec_validates_foreground_and_docker_backend():
    from paf.capabilities.build import _build_shell

    with pytest.raises(ValueError, match="background_commands"):
        _build_shell(None, {"executor": {"backend": "docker", "prepare_python": True}})
    with pytest.raises(ValueError, match="Docker backend"):
        _build_shell(
            None,
            {
                "background_commands": False,
                "executor": {"backend": "local", "prepare_python": True},
            },
        )


def test_shell_spec_reads_coding_setup_configuration(tmp_path):
    from paf.specs import _spec_shell_config

    path = tmp_path / "agent.yaml"
    path.write_text(
        "shell:\n  background_commands: false\n  executor:\n"
        "    backend: docker\n    prepare_python: true\n"
        "    setup_command: uv sync --locked\n    setup_timeout: 120\n"
    )
    config = _spec_shell_config(path)
    assert config is not None and config["background_commands"] is False
    assert config["executor"]["prepare_python"] is True
    assert config["executor"]["setup_command"] == "uv sync --locked"
    assert config["executor"]["setup_timeout"] == 120
