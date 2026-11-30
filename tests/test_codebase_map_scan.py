"""Scan-scope tests (spec §5.y): walk-everything-not-ignored + unparsed records.

Covers the scan-scope design:
- ``walk_all_files`` returns every file that isn't (gitignore ∪ owned-skip) — language
  agnostic, never hardcodes an extension.
- In-scope files with no parseable symbols appear in the artifacts as ``unparsed: true``
  records and land in the snapshot as *seen* (stable — never "changed").
- ``sync_changed`` reports only in-scope files whose content actually changed; gitignored /
  out-of-scope files (e.g. ``.venv/``) are never reported as "changed".
"""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import pytest
from pydantic_ai import ModelRetry

from paf.capabilities.codebase_map import (
    ArtifactKind,
    CodebaseMapToolset,
    FlatFileStorage,
    ScanInProgressError,
    ScanScope,
    _scan,
    run_codebase_map,
    scan_lock,
    walk_all_files,
)
from paf.capabilities.codebase_map._scan import index_is_consistent, scan_and_write


def _seed(root: Path, rel: str, content: str = "x") -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


# --------------------------------------------------------------------------- walk scope


def test_owned_skip_dirs_excluded_without_git(tmp_path: Path) -> None:
    """With no git repo, owned-skip dirs (.git, .agent-codeindex, History, archive,
    node_modules, __pycache__) are excluded; everything else is walked."""
    root = tmp_path / "project"
    root.mkdir()
    _seed(root, ".git/config")
    _seed(root, ".agent-codeindex/codebase_indexes/x/snapshot.json")
    _seed(root, "node_modules/pkg/index.js")
    _seed(root, "__pycache__/f.cpython-312.pyc")
    _seed(root, "History/old-note.md")
    _seed(root, "archive/stale.py")
    _seed(root, "src/a.py", "x = 1")
    _seed(root, "notes.md", "# note")
    _seed(root, "data.json", "{}")

    files = walk_all_files(root)
    rels = {p.relative_to(root).as_posix() for p in files}
    # everything that should be excluded stays out; in-scope files are walked
    for excluded in (
        ".git/config",
        ".agent-codeindex",
        "node_modules",
        "__pycache__",
        "History",
        "archive",
    ):
        assert not any(r.startswith(excluded) for r in rels), (
            f"{excluded} should be skipped"
        )
    assert rels == {"src/a.py", "notes.md", "data.json"}


def test_walk_is_language_agnostic(tmp_path: Path) -> None:
    """The walker never hardcodes an extension — code files AND non-code files both
    appear (the extractor decides what to parse, not the walk)."""
    root = tmp_path / "project"
    root.mkdir()
    _seed(root, "mod.py")
    _seed(root, "app.ts")
    _seed(root, "index.html")
    _seed(root, "logo.png", b"\x89PNG\r\n".decode("latin1"))
    rels = {p.relative_to(root).as_posix() for p in walk_all_files(root)}
    assert rels == {"mod.py", "app.ts", "index.html", "logo.png"}


def test_gitignore_excludes_with_real_git(tmp_path: Path) -> None:
    """When the scan root is a real git repo, git-check-ignore excludes gitignored
    files (.venv, data/, tests/results/) and honors owned-skip (History)."""
    root = tmp_path / "project"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".gitignore").write_text(
        ".venv/\ndata/\ntests/results/\n__pycache__/\n", encoding="utf-8"
    )
    _seed(root, ".venv/lib/python/site.py")
    _seed(root, "data/paf/run.json")
    _seed(root, "tests/results/out.json")
    _seed(root, "src/mod.py")
    _seed(root, "History/stale.md")

    rels = {p.relative_to(root).as_posix() for p in walk_all_files(root)}
    # .gitignore itself is a real repo file (in scope); gitignored + owned-skip excluded
    assert rels == {"src/mod.py", ".gitignore"}


def test_scan_scope_in_scope_direct(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    _seed(root, "a.py")
    _seed(root, "History/x.md")
    scope = ScanScope(root)
    assert scope.in_scope(root / "a.py")
    assert not scope.in_scope(root / "History" / "x.md")


# --------------------------------------------------------------------------- unparsed records


def test_scan_and_write_records_unparsed_files(tmp_path: Path) -> None:
    """In-scope files with no parseable symbols appear in index + manifest as
    unparsed:true, and are snapshotted as seen (so they never read as 'changed')."""
    root = tmp_path / "project"
    root.mkdir()
    _seed(root, "mod.py", "def f():\n    return 1\n")
    _seed(root, "notes.md", "just a note")
    _seed(root, "data.json", "{}")

    store = FlatFileStorage()
    summary = scan_and_write(root, store)
    assert summary["files_found"] == 3
    assert set(summary["unparsed"]) == {"notes.md", "data.json"}

    index = store.read(ArtifactKind.INDEX, root)["files"]
    by_path = {m["path"]: m for m in index}
    assert by_path["mod.py"]["unparsed"] is False
    assert by_path["mod.py"]["symbols"] == ["f"]
    assert by_path["notes.md"]["unparsed"] is True
    assert by_path["notes.md"]["language"] is None
    assert by_path["data.json"]["unparsed"] is True

    manifest = store.read(ArtifactKind.MANIFEST, root)["files"]
    assert manifest["notes.md"]["unparsed"] is True
    assert manifest["mod.py"]["unparsed"] is False

    # unparsed files are in the snapshot too -> seen, stable
    snapshot = store.read(ArtifactKind.SNAPSHOT, root)["files"]
    assert "notes.md" in snapshot and "data.json" in snapshot


# --------------------------------------------------------------------------- freshness scope


def test_sync_changed_ignores_out_of_scope_files(tmp_path: Path) -> None:
    """sync_changed must NOT report gitignored/out-of-scope files (e.g. .venv) as
    'changed' — the root cause of the 62,715-false-changed bug. It reports only real
    in-scope changes."""
    root = tmp_path / "project"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".gitignore").write_text(".venv/\n", encoding="utf-8")

    store = FlatFileStorage()
    scan_and_write(root, store)  # snapshot wins scope: only in-scope files

    # nothing changed -> empty (no false positives from .venv)
    assert store.sync_changed(root) == set()

    # touch a gitignored file -> still not "changed" (out of scope)
    venv_file = root / ".venv" / "x.py"
    venv_file.parent.mkdir(parents=True, exist_ok=True)
    venv_file.write_text("v2" * 100, encoding="utf-8")
    assert store.sync_changed(root) == set()

    # change a real in-scope file -> it IS reported
    mod = root / "mod.py"
    mod.write_text("def f():\n    return 2\n", encoding="utf-8")
    mod.write_text("def f():\n    return 99999\n", encoding="utf-8")
    changed = store.sync_changed(root)
    assert "mod.py" in changed
    assert not any(".venv" in c for c in changed)


# ------------------------------------------------------------ scan_id commit marker


class _RecordingStorage(FlatFileStorage):
    """Records write order; optionally fails on one artifact kind."""

    def __init__(self, fail_on: ArtifactKind | None = None) -> None:
        super().__init__()
        self.fail_on = fail_on
        self.writes: list[ArtifactKind] = []

    def write(self, kind, scan_root, payload) -> None:
        if kind == self.fail_on:
            raise OSError(f"injected failure writing {kind}")
        self.writes.append(kind)
        super().write(kind, scan_root, payload)


def test_scan_writes_one_scan_id_and_snapshot_last(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    _seed(root, "mod.py", "def f():\n    return 1\n")

    store = _RecordingStorage()
    scan_and_write(root, store)

    assert store.writes[-1] == ArtifactKind.SNAPSHOT
    ids = {store.read(kind, root)["scan_id"] for kind in store.writes}
    assert len(ids) == 1 and None not in ids
    assert index_is_consistent(store, root)


def test_interrupted_scan_is_rescanned_on_next_read(tmp_path: Path) -> None:
    """A scan that dies after the index is written must not be served as fresh,
    even when the files on disk still match the snapshot."""
    root = tmp_path / "project"
    root.mkdir()
    _seed(root, "mod.py", "def f():\n    return 1\n")
    scan_and_write(root, FlatFileStorage())

    broken = _RecordingStorage(fail_on=ArtifactKind.MANIFEST)
    with pytest.raises(OSError):
        scan_and_write(root, broken)
    assert broken.writes == [ArtifactKind.INDEX]

    store = FlatFileStorage()
    assert store.sync_changed(root) == set()  # the files alone look fresh
    assert not index_is_consistent(store, root)

    CodebaseMapToolset(scan_root=root, storage=store).get_overview()

    assert index_is_consistent(store, root)


def test_index_without_scan_id_is_rebuilt_once(tmp_path: Path) -> None:
    """Indexes written before scan ids existed can't be trusted; the next read
    rebuilds them, and the rebuilt set is consistent."""
    root = tmp_path / "project"
    root.mkdir()
    _seed(root, "mod.py", "def f():\n    return 1\n")
    store = FlatFileStorage()
    scan_and_write(root, store)
    for kind in (ArtifactKind.INDEX, ArtifactKind.SNAPSHOT):
        payload = store.read(kind, root)
        del payload["scan_id"]
        store.write(kind, root, payload)
    assert not index_is_consistent(store, root)

    CodebaseMapToolset(scan_root=root, storage=store).get_overview()

    assert index_is_consistent(store, root)


# ------------------------------------------------------------------ scan lock

_HOLD_LOCK = """
import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o644)
fcntl.flock(fd, fcntl.LOCK_EX)
print("locked", flush=True)
sys.stdin.read()  # hold until the parent closes stdin
"""


def _scanned(tmp_path: Path) -> tuple[Path, FlatFileStorage]:
    root = tmp_path / "project"
    root.mkdir()
    _seed(root, "mod.py", "def f():\n    return 1\n")
    store = FlatFileStorage()
    scan_and_write(root, store)
    return root, store


def test_scan_lock_excludes_another_process(tmp_path: Path) -> None:
    root, store = _scanned(tmp_path)
    lock_path = store.index_dir(root.resolve()) / "scan.lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD_LOCK, str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline() == "locked\n"
        with pytest.raises(ScanInProgressError):
            with scan_lock(store, root, wait_s=0.2):
                pass
    finally:
        assert holder.stdin is not None
        holder.stdin.close()
        holder.wait(timeout=10)

    with scan_lock(store, root, wait_s=1):
        pass  # free again once the holder exits


def test_ensure_fresh_reports_scan_in_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store = _scanned(tmp_path)
    _seed(root, "mod.py", "def f():\n    return 22222\n")  # stale now
    monkeypatch.setattr(_scan, "SCAN_LOCK_WAIT_S", 0.2)
    toolset = CodebaseMapToolset(scan_root=root, storage=store)

    with scan_lock(store, root):
        failed: list[BaseException] = []
        # Another thread opens its own descriptor, so flock excludes it too.
        t = threading.Thread(
            target=lambda: _capture(toolset.get_overview, failed), daemon=True
        )
        t.start()
        t.join(timeout=5)

    assert len(failed) == 1 and isinstance(failed[0], ModelRetry)


def test_waiting_scan_skips_when_the_holder_already_refreshed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read that waited behind another scan re-checks and doesn't scan again."""
    root, store = _scanned(tmp_path)
    _seed(root, "mod.py", "def f():\n    return 22222\n")  # stale now
    real_scan = _scan.scan_and_write
    waiter_scans: list[Path] = []
    monkeypatch.setattr(
        _scan, "scan_and_write", lambda r, s=None: waiter_scans.append(Path(r))
    )
    toolset = CodebaseMapToolset(scan_root=root, storage=store)

    with scan_lock(store, root):
        t = threading.Thread(target=toolset.get_overview, daemon=True)
        t.start()
        t.join(timeout=0.3)
        assert t.is_alive()  # blocked on the lock
        real_scan(root, store)  # the holder refreshes the index
    t.join(timeout=10)

    assert not t.is_alive()
    assert waiter_scans == []
    assert index_is_consistent(store, root)


def test_concurrent_scans_do_not_interleave(tmp_path: Path) -> None:
    """Scan A pauses after its index write; scan B must wait, then find the
    set fresh, so the final set comes from one scan only."""
    root, _ = _scanned(tmp_path)
    _seed(root, "mod.py", "def f():\n    return 22222\n")  # stale now
    paused, resume = threading.Event(), threading.Event()

    class _PausingStorage(FlatFileStorage):
        def write(self, kind, scan_root, payload) -> None:
            super().write(kind, scan_root, payload)
            if kind == ArtifactKind.INDEX:
                paused.set()
                resume.wait(timeout=10)

    a = threading.Thread(
        target=CodebaseMapToolset(
            scan_root=root, storage=_PausingStorage()
        ).get_overview,
        daemon=True,
    )
    a.start()
    assert paused.wait(timeout=10)

    b_store = _RecordingStorage()
    b = threading.Thread(
        target=CodebaseMapToolset(scan_root=root, storage=b_store).get_overview,
        daemon=True,
    )
    b.start()
    b.join(timeout=0.3)
    assert b.is_alive()  # waiting for A's lock

    resume.set()
    a.join(timeout=10)
    b.join(timeout=10)

    assert b_store.writes == []  # B re-checked and found A's set fresh
    assert index_is_consistent(FlatFileStorage(), root)


def _capture(fn, errors: list[BaseException]) -> None:
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001 - the test inspects it
        errors.append(exc)


# ----------------------------------------------------------- run_codebase_map (entry point)


def test_run_codebase_map_explicit_root(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    _seed(root, "mod.py", "def f():\n    return 1\n")
    res = run_codebase_map(root)
    assert res["extracted"] == 1
    assert res["total_symbols"] >= 1
    assert "mod.py" in str(res["index_dir"]) or Path(res["index_dir"]).exists()


def test_run_codebase_map_defaults_to_cwd(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "cwdrepo"
    root.mkdir()
    _seed(root, "top.py", "def top():\n    return 1\n")
    monkeypatch.chdir(root)
    res = run_codebase_map()
    assert Path(res["scan_root"]).resolve() == root.resolve()
    assert res["extracted"] >= 1
