"""Git hook directories inside a workspace, which agents must not write.

Git runs hook scripts on the host during ordinary commands (commit, push,
checkout), outside any sandbox. Hooks under ``.git/hooks`` are already covered by
the ``.git`` protections, but a repository can point ``core.hooksPath`` at a
tracked directory such as ``.githooks``. An agent that can write there plants
code the user's next ``git push`` runs. Both the host-side file tools (read-only
patterns) and the Docker sandbox (empty overlays) protect the paths found here.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

# Hook directories by convention, protected even before a repository's config
# points at them (setup scripts often run `git config core.hooksPath .githooks`).
CONVENTIONAL_HOOK_DIRS: tuple[str, ...] = (".githooks", ".husky")

# Every hook git can run (githooks(5)), for a ``core.hooksPath`` that is the
# workspace root itself, where only the hook names can be protected.
GIT_HOOK_NAMES: tuple[str, ...] = (
    "applypatch-msg",
    "pre-applypatch",
    "post-applypatch",
    "pre-commit",
    "pre-merge-commit",
    "prepare-commit-msg",
    "commit-msg",
    "post-commit",
    "pre-rebase",
    "post-checkout",
    "post-merge",
    "pre-push",
    "pre-receive",
    "update",
    "proc-receive",
    "post-receive",
    "post-update",
    "reference-transaction",
    "push-to-checkout",
    "pre-auto-gc",
    "post-rewrite",
    "sendemail-validate",
    "fsmonitor-watchman",
    "p4-changelist",
    "p4-prepare-changelist",
    "p4-post-changelist",
    "p4-pre-submit",
    "post-index-change",
)


def _git(root: Path, *args: str) -> str | None:
    """Stdout of a read-only git query, or ``None`` if git is missing or fails.

    ``config`` and ``rev-parse`` read configuration only; neither runs hooks or
    an fsmonitor.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    out = result.stdout.strip()
    return out if result.returncode == 0 and out else None


def configured_hooks_dir(root: Path) -> Path | None:
    """The resolved ``core.hooksPath`` when it is ``root`` or inside it.

    A relative value is relative to the working tree's top level, which can be
    above ``root``. A directory outside ``root`` is unreachable to an agent
    confined there, so it is not reported. The directory may not exist yet.
    """
    root = Path(os.path.realpath(root))
    value = _git(root, "config", "--type=path", "--get", "core.hooksPath")
    if value is None:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = Path(_git(root, "rev-parse", "--show-toplevel") or root) / path
    resolved = Path(os.path.realpath(path))
    return resolved if resolved.is_relative_to(root) else None


def hook_dirs(root: Path) -> list[Path]:
    """Resolved hook directories at or inside ``root``: conventional and configured.

    Conventional directories are listed only when they exist; a symlinked one is
    reported by its target when that is inside ``root``.
    """
    root = Path(os.path.realpath(root))
    found: list[Path] = []
    for name in CONVENTIONAL_HOOK_DIRS:
        path = root / name
        if path.is_dir():
            resolved = Path(os.path.realpath(path))
            if resolved.is_relative_to(root) and resolved not in found:
                found.append(resolved)
    configured = configured_hooks_dir(root)
    if configured is not None and configured not in found:
        found.append(configured)
    return found


def hook_protected_patterns(root: Path) -> list[str]:
    """Root-relative file-tool patterns that make every hook path read-only."""
    real_root = Path(os.path.realpath(root))
    patterns: list[str] = []
    for name in CONVENTIONAL_HOOK_DIRS:
        patterns += [name, f"{name}/*"]
    for path in hook_dirs(root):
        if path == real_root:
            patterns += GIT_HOOK_NAMES
            continue
        rel = path.relative_to(real_root).as_posix()
        if rel not in patterns:
            patterns += [rel, f"{rel}/*"]
    return patterns
