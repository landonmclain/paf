"""A sandboxed command that never finished is reported as interrupted, not as exit 0."""

from __future__ import annotations

import os
import signal
import subprocess
import time
import uuid

import anyio
import pytest

from paf.capabilities._sandbox._docker import (
    DockerExecutor,
    _split_exit_status,
    docker_available,
)

needs_docker = pytest.mark.skipif(not docker_available(), reason="Docker not available")

MARKER = "paf-exit-abc="


def test_split_exit_status_strips_the_status_line():
    err, status = _split_exit_status(f"boom\n\n{MARKER}3\n", MARKER)
    assert (err, status) == ("boom\n", 3)
    assert _split_exit_status(f"\n{MARKER}0\n", MARKER) == ("", 0)


def test_split_exit_status_uses_the_last_status_line():
    # Guest output that happens to contain the marker can't fake the status.
    err, status = _split_exit_status(f"\n{MARKER}0\nmore\n\n{MARKER}2\n", MARKER)
    assert status == 2 and err == f"\n{MARKER}0\nmore\n"


def test_split_exit_status_without_a_status_line():
    assert _split_exit_status("partial output", MARKER) == ("partial output", None)


def test_client_exit_0_without_status_reports_interrupted(tmp_path, monkeypatch):
    async def noop():
        return None

    monkeypatch.setattr("paf.capabilities._sandbox._docker._reap_once", noop)
    ex = DockerExecutor(mode="exec")
    closed = []

    async def ensure(cwd):
        ex._container_id = "fake"  # noqa: SLF001

    async def docker(args, *, timeout=60.0):
        return 0, "partial", ""

    async def close():
        closed.append(True)

    monkeypatch.setattr(ex, "_ensure_container", ensure)
    monkeypatch.setattr(ex, "_docker", docker)
    monkeypatch.setattr(ex, "close", close)
    result = anyio.run(lambda: ex.run("sleep 60", cwd=tmp_path, env=None, timeout=30))
    assert result.exit_code == -1 and not result.timed_out
    assert "interrupted before it reported an exit status" in result.stderr
    assert result.stdout == "partial"
    assert closed == [True]


def _container_exists(name: str) -> bool:
    out = subprocess.run(
        ["docker", "ps", "-a", "-q", "--filter", f"name=^{name}$"],
        capture_output=True,
        text=True,
    ).stdout
    return bool(out.strip())


def _exec_client_pids(container_id: str) -> list[int]:
    out = subprocess.run(
        ["pgrep", "-f", f"docker exec {container_id}"], capture_output=True, text=True
    ).stdout
    return [int(pid) for pid in out.split()]


@needs_docker
@pytest.mark.parametrize("mode", ["exec", "run"])
def test_exit_status_and_stderr_pass_through(tmp_path, mode):
    async def scenario():
        ex = DockerExecutor(mode=mode)
        try:
            return await ex.run(
                "echo out; echo err >&2; exit 3", cwd=tmp_path, env=None, timeout=60
            )
        finally:
            await ex.close()

    result = anyio.run(scenario)
    assert result.exit_code == 3
    assert result.stdout == "out\n"
    assert result.stderr == "err\n"


@needs_docker
def test_sigterm_to_the_exec_client_reports_interrupted(tmp_path):
    name = f"paf-test-{uuid.uuid4().hex[:8]}"

    async def scenario():
        ex = DockerExecutor(mode="exec", container_name=name)
        await ex.run("true", cwd=tmp_path, env=None, timeout=60)
        container_id = ex._container_id  # noqa: SLF001
        assert container_id is not None

        async def terminate_client():
            # What systemd's stop does to every process in paf-sse's group.
            for _ in range(100):
                pids = _exec_client_pids(container_id)
                if pids:
                    for pid in pids:
                        os.kill(pid, signal.SIGTERM)
                    return
                await anyio.sleep(0.1)
            raise AssertionError("docker exec client never started")

        async with anyio.create_task_group() as tg:
            tg.start_soon(terminate_client)
            result = await ex.run("sleep 60", cwd=tmp_path, env=None, timeout=90)
        await ex.close()
        return result

    started = time.monotonic()
    result = anyio.run(scenario)
    assert time.monotonic() - started < 45
    assert result.exit_code != 0 and not result.timed_out
    assert "interrupted before it reported an exit status" in result.stderr
    assert not _container_exists(name)


@needs_docker
def test_cancelling_a_running_exec_command_removes_its_container(tmp_path):
    name = f"paf-test-{uuid.uuid4().hex[:8]}"

    async def scenario():
        ex = DockerExecutor(mode="exec", container_name=name)
        await ex.run("true", cwd=tmp_path, env=None, timeout=60)
        assert _container_exists(name)
        with anyio.move_on_after(2) as scope:
            await ex.run("sleep 60", cwd=tmp_path, env=None, timeout=90)
        assert scope.cancelled_caught

    started = time.monotonic()
    anyio.run(scenario)
    assert time.monotonic() - started < 45
    assert not _container_exists(name)


def test_shell_spec_reads_default_timeout(tmp_path):
    from paf.capabilities.build import _build_shell
    from paf.specs import _spec_shell_config

    path = tmp_path / "agent.yaml"
    path.write_text("shell:\n  default_timeout: 300\n")
    config = _spec_shell_config(path)
    assert config == {"default_timeout": 300}
    assert _build_shell(None, config).default_timeout == 300.0
    assert _build_shell(None, None).default_timeout == 30.0


@pytest.mark.parametrize("value", ["300", 0, -5, True])
def test_shell_spec_rejects_a_bad_default_timeout(tmp_path, value):
    import yaml

    from paf.specs import _spec_shell_config

    path = tmp_path / "agent.yaml"
    path.write_text(yaml.safe_dump({"shell": {"default_timeout": value}}))
    with pytest.raises(ValueError, match="default_timeout"):
        _spec_shell_config(path)


def test_coding_leaf_shell_waits_long_enough_for_tests(tmp_path):
    from paf.capabilities.subagents import load_leaf

    leaf = load_leaf(
        "coding_subagent", store=None, filesystem_config=None, project_root=tmp_path
    )
    shell = next(
        cap
        for cap in leaf.agent.root_capability.capabilities
        if type(cap).__name__ == "Shell"
    )
    assert shell.default_timeout == 300.0
