"""Per-run Docker environment for coding agents.

Dependencies are prepared once in an online container; commands then run in a
child-owned offline container with the same private environment and project mount.

Setup sees the project read-only, so everything it installs lives in the private
environment (``/paf-coding``). A Python venv goes at ``/paf-coding/venv``. A JS
project's packages go at ``/paf-coding/js/<rel>/node_modules``, installed from
copies of its manifests; each such tree is mounted over the project's own
``<rel>/node_modules`` for the offline commands.
"""

from __future__ import annotations

import os
import posixpath
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

import anyio
from anyio.to_thread import run_sync

from ._docker import DockerExecutor, _reap_once, docker_available
from ._protocol import BackgroundHandle, BackgroundStatus, ExecResult

_ENV = "/paf-coding"
_WORKSPACE = "/workspace"  # DockerExecutor's default mount point
_OWNER_MARKER = ".paf-coding-owner"
_DEFAULT_SETUP = (
    "python -m venv /paf-coding/venv && "
    "/paf-coding/venv/bin/pip install uv && "
    "UV_PROJECT_ENVIRONMENT=/paf-coding/venv "
    "/paf-coding/venv/bin/uv sync --locked"
)


class _SetupFailed(OSError):
    """Preparing the environment failed; no command can run in this sandbox."""


def _setup_failure_message(command: str, detail: str) -> str:
    return (
        "[sandbox] Your command did not run. Preparing the sandbox's "
        "environment failed, so no command can run in this task.\n"
        f"Setup command: {command}\n"
        f"{detail.strip()}\n"
        "If the project's dependencies changed (pyproject.toml no longer matches "
        "uv.lock, or package.json no longer matches its lockfile), the lockfile "
        "has to be updated outside the sandbox (`uv lock`, `npm install`, "
        "`pnpm install`). Report this to the parent rather than retrying."
    )


def _node_modules_mounts(directory: Path, cwd: Path) -> tuple[tuple[Path, str], ...]:
    """Mounts for the ``node_modules`` trees setup built under ``<env>/js``.

    ``js/<rel>/node_modules`` is mounted over ``<rel>/node_modules`` in the
    workspace, shadowing any host copy without touching it. ``<rel>`` must be an
    existing, non-symlinked directory of the project; the mount point is created
    on the host first, as this user, so Docker does not create it as root.
    """
    root = directory / "js"
    if root.is_symlink() or not root.is_dir():
        return ()
    mounts: list[tuple[Path, str]] = []
    for parent, dirs, _files in os.walk(root):
        if "node_modules" in dirs:
            built = Path(parent) / "node_modules"
            rel = built.parent.relative_to(root)
            project = cwd / rel
            target = project / "node_modules"
            if (
                not built.is_symlink()
                and ":" not in str(rel)
                and project.is_dir()
                and project.resolve()
                == project  # no symlink on the way (cwd is resolved)
                and not target.is_symlink()
                and (target.is_dir() or not target.exists())
            ):
                target.mkdir(exist_ok=True)
                container = posixpath.normpath(
                    posixpath.join(_WORKSPACE, rel.as_posix(), "node_modules")
                )
                mounts.append((built, container))
        dirs[:] = [name for name in dirs if name != "node_modules"]
    return tuple(mounts)


def _reap_stale_environments() -> None:
    """Remove our abandoned per-run environments after container reaping.

    Only directories owned by this user, carrying our marker, and whose owner
    PID no longer exists are eligible. A reused PID can delay cleanup safely.
    """
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return
    root = Path(tempfile.gettempdir())
    for path in root.glob("paf-coding-*"):
        try:
            if path.is_symlink() or not path.is_dir() or path.stat().st_uid != getuid():
                continue
            marker = path / _OWNER_MARKER
            if marker.is_symlink():
                continue
            value = marker.read_text(encoding="ascii").strip()
            if not value.isascii() or not value.isdecimal():
                continue
            pid = int(value)
            if pid <= 0:
                continue
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                remaining = subprocess.run(
                    [
                        "docker",
                        "ps",
                        "-a",
                        "-q",
                        "--filter",
                        f"label=paf.sandbox.pid={pid}",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=10,
                )
                if remaining.stdout.strip():
                    continue
                shutil.rmtree(path)
            except PermissionError:
                continue
        except (OSError, ValueError, subprocess.SubprocessError):
            continue


class CodingDockerExecutor:
    """A single child run's environment; never forwards host environment."""

    def __init__(
        self,
        *,
        image: str = "python:3.12-slim",
        setup_command: str = _DEFAULT_SETUP,
        setup_timeout: float = 300,
        exclude: Sequence[str] = (),
        memory: str = "1g",
        cpus: str = "1.0",
        pids_limit: int = 256,
    ) -> None:
        self._image = image
        self._setup_command = setup_command
        self._setup_timeout = setup_timeout
        self._exclude = tuple(exclude)
        self._memory = memory
        self._cpus = cpus
        self._pids_limit = pids_limit
        self._directory: Path | None = None
        self._root: Path | None = None
        self._offline: DockerExecutor | None = None
        self._setup_lock = anyio.Lock()
        self._setup_failure: str | None = None
        self._closed = False

    def _executor(
        self,
        *,
        online: bool,
        directory: Path,
        mounts: Sequence[tuple[Path, str]] = (),
    ) -> DockerExecutor:
        return DockerExecutor(
            image=self._image,
            mode="run" if online else "exec",
            network="bridge" if online else "none",
            exclude=self._exclude,
            memory=self._memory,
            cpus=self._cpus,
            pids_limit=self._pids_limit,
            workspace_readonly=online,
            tmpfs=("/tmp:rw,size=256m,nosuid",),
            extra_mounts=((directory, _ENV), *mounts),
        )

    async def _prepare(self, cwd: Path) -> None:
        async with self._setup_lock:
            if self._closed:
                raise OSError("Coding sandbox is closed")
            cwd = cwd.resolve()
            if self._directory is not None:
                if cwd != self._root:
                    raise OSError(
                        "Coding sandbox project root cannot change during a run"
                    )
                return
            if not docker_available():
                raise OSError("Docker is unavailable; coding commands cannot run")
            await _reap_once()
            await run_sync(_reap_stale_environments)
            directory = Path(tempfile.mkdtemp(prefix="paf-coding-"))
            setup = self._executor(online=True, directory=directory)
            try:
                (directory / _OWNER_MARKER).write_text(
                    str(os.getpid()), encoding="ascii"
                )
                command = (
                    "export HOME=/tmp UV_CACHE_DIR=/paf-coding/uv-cache "
                    "PIP_CACHE_DIR=/paf-coding/pip-cache PIP_DISABLE_PIP_VERSION_CHECK=1 "
                    "UV_PROJECT_ENVIRONMENT=/paf-coding/venv; " + self._setup_command
                )
                result = await setup.run(
                    command, cwd=cwd, env=None, timeout=self._setup_timeout
                )
                if result.timed_out:
                    raise _SetupFailed(
                        _setup_failure_message(
                            self._setup_command,
                            f"It timed out after {self._setup_timeout}s.",
                        )
                    )
                if result.exit_code:
                    detail = (result.stderr or result.stdout)[-4000:]
                    raise _SetupFailed(
                        _setup_failure_message(
                            self._setup_command,
                            detail or f"It exited {result.exit_code} with no output.",
                        )
                    )
            except BaseException:
                shutil.rmtree(directory, ignore_errors=True)
                raise
            self._directory = directory
            self._root = cwd
            self._offline = self._executor(
                online=False,
                directory=directory,
                mounts=await run_sync(_node_modules_mounts, directory, cwd),
            )

    async def run(
        self, command: str, *, cwd: Path, env: dict[str, str] | None, timeout: float
    ) -> ExecResult:
        del env  # Host environment and its credentials never enter the guest.
        # A failed setup is a result, not an error: raising would make the shell
        # tool ask the model to retry, and each retry would rerun the online
        # setup and fail the same way until the run aborts. Remembered for the
        # rest of this executor's run.
        if self._setup_failure is None:
            try:
                await self._prepare(cwd)
            except _SetupFailed as exc:
                self._setup_failure = str(exc)
        if self._setup_failure is not None:
            return ExecResult(stdout="", stderr=self._setup_failure, exit_code=1)
        assert self._offline is not None
        wrapped = (
            "export HOME=/tmp UV_CACHE_DIR=/paf-coding/uv-cache "
            "PIP_CACHE_DIR=/paf-coding/pip-cache "
            "UV_PROJECT_ENVIRONMENT=/paf-coding/venv UV_OFFLINE=1 "
            "PATH=/paf-coding/venv/bin:/usr/local/bin:/usr/bin:/bin; "
            f"exec sh -c {shlex.quote(command)}"
        )
        return await self._offline.run(wrapped, cwd=cwd, env=None, timeout=timeout)

    async def close(self) -> None:
        self._closed = True
        if self._offline is not None:
            await self._offline.close()
            self._offline = None
        if self._directory is not None:
            shutil.rmtree(self._directory, ignore_errors=True)
            self._directory = None

    async def start(
        self,
        command: str,
        *,
        cwd: Path,
        env: dict[str, str] | None,
        output_path: Path | None = None,
    ) -> BackgroundHandle:
        raise RuntimeError(
            "Background shell commands are disabled for coding sandboxes"
        )

    async def check(self, handle: BackgroundHandle) -> BackgroundStatus:
        raise RuntimeError(
            "Background shell commands are disabled for coding sandboxes"
        )

    async def stop(self, handle: BackgroundHandle) -> BackgroundStatus:
        raise RuntimeError(
            "Background shell commands are disabled for coding sandboxes"
        )
