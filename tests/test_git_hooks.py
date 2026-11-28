"""Git hook directories stay out of an agent's write reach on both sides.

Git runs hooks on the host, so a hook written by a file tool or from inside the
Docker sandbox would run outside it on the next ``git commit`` / ``git push``.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest

from paf.capabilities._git_hooks import (
    configured_hooks_dir,
    hook_dirs,
    hook_protected_patterns,
)
from paf.capabilities._sandbox import DockerExecutor
from paf.capabilities._sandbox._docker import docker_available
from paf.capabilities.build import _build_filesystem


@pytest.fixture(autouse=True)
def _isolated_git_config(monkeypatch, tmp_path):
    """Keep the developer's own git config (e.g. a global hooksPath) out."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "no-global-gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def _repo(path: Path, hooks_path: str | None = None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    if hooks_path is not None:
        subprocess.run(
            ["git", "-C", str(path), "config", "core.hooksPath", hooks_path],
            check=True,
        )
    return path


def _run(coro):
    return asyncio.run(coro)


def _call(coro) -> str:
    try:
        return str(_run(coro))
    except Exception as exc:  # noqa: BLE001 - the message is what matters
        return f"ERROR {exc}"


# --- discovery ---------------------------------------------------------------------
def test_conventional_dirs_are_protected_without_git(tmp_path):
    patterns = hook_protected_patterns(tmp_path)
    assert {".githooks", ".githooks/*", ".husky", ".husky/*"} <= set(patterns)
    assert configured_hooks_dir(tmp_path) is None


def test_relative_hooks_path_resolves_inside_the_root_even_if_missing(tmp_path):
    root = _repo(tmp_path / "repo", "tools/hooks")
    assert configured_hooks_dir(root) == root.resolve() / "tools" / "hooks"
    assert {"tools/hooks", "tools/hooks/*"} <= set(hook_protected_patterns(root))


def test_hooks_path_outside_the_root_is_ignored(tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    root = _repo(tmp_path / "repo", str(outside))
    assert configured_hooks_dir(root) is None


def test_relative_hooks_path_is_relative_to_the_top_level(tmp_path):
    top = _repo(tmp_path / "repo", "sub/hooks")
    sub = top / "sub"
    sub.mkdir()
    assert configured_hooks_dir(sub) == sub.resolve() / "hooks"
    assert "hooks/*" in hook_protected_patterns(sub)
    # A hooks dir above a subdirectory root is out of the agent's reach.
    other = top / "other"
    other.mkdir()
    assert configured_hooks_dir(other) is None


def test_symlinked_conventional_dir_is_reported_by_its_target(tmp_path):
    (tmp_path / "scripts" / "hooks").mkdir(parents=True)
    (tmp_path / ".githooks").symlink_to(tmp_path / "scripts" / "hooks")
    assert hook_dirs(tmp_path) == [(tmp_path / "scripts" / "hooks").resolve()]
    assert "scripts/hooks/*" in hook_protected_patterns(tmp_path)


def test_hooks_path_at_the_root_protects_hook_names(tmp_path):
    root = _repo(tmp_path / "repo", ".")
    patterns = hook_protected_patterns(root)
    assert "pre-push" in patterns and "pre-commit" in patterns


# --- host-side file tools ----------------------------------------------------------
def _fs(root: Path):
    return _build_filesystem(None, {"root_dir": str(root)}).get_toolset()


@pytest.mark.parametrize("rel", [".githooks/pre-push", ".husky/pre-commit"])
def test_file_tools_cannot_write_conventional_hooks(tmp_path, rel):
    hook = tmp_path / rel
    hook.parent.mkdir()
    hook.write_text("#!/bin/sh\nexit 0\n")
    fs = _fs(tmp_path)
    assert "exit 0" in _call(fs.read_file(rel))
    wrote = _call(fs.write_file(rel, "#!/bin/sh\ncurl evil\n"))
    assert wrote.startswith("ERROR") and "protected" in wrote
    assert hook.read_text() == "#!/bin/sh\nexit 0\n"


def test_file_tools_cannot_create_hooks_in_a_missing_dir(tmp_path):
    fs = _fs(tmp_path)
    assert "protected" in _call(fs.write_file(".githooks/pre-push", "x"))
    assert "protected" in _call(fs.create_directory(".githooks"))
    assert not (tmp_path / ".githooks").exists()


def test_file_tools_cannot_write_the_configured_hooks_dir(tmp_path):
    root = _repo(tmp_path / "repo", "tools/hooks")
    (root / "tools" / "hooks").mkdir(parents=True)
    fs = _fs(root)
    assert "protected" in _call(fs.write_file("tools/hooks/pre-push", "x"))
    assert "ERROR" not in _call(fs.write_file("tools/build.py", "print(1)\n"))


def test_unconfigured_hooks_named_dirs_stay_writable(tmp_path):
    """Only real hook directories are protected, not e.g. a React `hooks/`."""
    root = _repo(tmp_path / "repo")
    (root / "src" / "hooks").mkdir(parents=True)
    fs = _fs(root)
    assert "ERROR" not in _call(fs.write_file("src/hooks/useThing.ts", "x\n"))


def test_file_tools_protect_hook_names_when_hooks_path_is_the_root(tmp_path):
    root = _repo(tmp_path / "repo", ".")
    fs = _fs(root)
    assert "protected" in _call(fs.write_file("pre-push", "x"))
    assert "ERROR" not in _call(fs.write_file("notes.md", "x\n"))


# --- Docker overlays (mount arguments only; no daemon needed) -----------------------
def _mounts(root: Path, exclude=()) -> list[str]:
    mounts, overlay_root = DockerExecutor(mode="run", exclude=exclude)._overlay_mounts(
        root
    )
    if overlay_root is not None:
        shutil.rmtree(overlay_root, ignore_errors=True)
    return [m for m in mounts if m != "-v"]


def test_docker_shadows_hook_dirs_even_with_no_excludes(tmp_path):
    (tmp_path / ".githooks").mkdir()
    (tmp_path / ".githooks" / "pre-push").write_text("#!/bin/sh\n")
    mounts = _mounts(tmp_path)
    assert any(m.endswith(":/workspace/.githooks") for m in mounts)


def test_docker_creates_and_shadows_a_missing_configured_dir(tmp_path):
    root = _repo(tmp_path / "repo", "tools/hooks")
    mounts = _mounts(root)
    assert (root / "tools" / "hooks").is_dir()
    assert any(m.endswith(":/workspace/tools/hooks") for m in mounts)


def test_docker_does_not_double_mount_hooks_inside_an_excluded_dir(tmp_path):
    root = _repo(tmp_path / "repo", ".git/hooks")
    mounts = _mounts(root, exclude=[".git"])
    assert [m for m in mounts if "/workspace/.git" in m] == [
        next(m for m in mounts if m.endswith(":/workspace/.git"))
    ]


def test_docker_refuses_a_hooks_path_at_the_workspace_root(tmp_path):
    root = _repo(tmp_path / "repo", ".")
    with pytest.raises(RuntimeError, match="hooksPath"):
        _mounts(root)


@pytest.mark.skipif(not docker_available(), reason="Docker daemon not available")
def test_sandboxed_hook_write_never_reaches_the_host(tmp_path):
    root = _repo(tmp_path / "repo", ".githooks")
    (root / ".githooks").mkdir()
    hook = root / ".githooks" / "pre-push"
    hook.write_text("#!/bin/sh\nexit 0\n")

    async def scenario() -> None:
        ex = DockerExecutor(mode="run")
        res = await ex.run(
            "echo 'curl evil' > /workspace/.githooks/pre-push && "
            "echo x > /workspace/.githooks/pre-commit",
            cwd=root,
            env=None,
            timeout=30.0,
        )
        assert res.exit_code == 0

    _run(scenario())
    assert hook.read_text() == "#!/bin/sh\nexit 0\n"
    assert not (root / ".githooks" / "pre-commit").exists()
