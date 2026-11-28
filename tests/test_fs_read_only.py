"""``filesystem.read_only`` offers only the read tools, and a leaf can't undo it."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import yaml

from paf.capabilities.build import _build_filesystem
from paf.specs import _spec_filesystem_config

WRITE_TOOLS = {"write_file", "edit_file", "create_directory"}
READ_TOOLS = {"read_file", "list_directory", "search_files", "find_files", "file_info"}


def _run(coro):
    return asyncio.run(coro)


def _fs(root: Path, **config):
    return _build_filesystem(None, {"root_dir": str(root), **config})


def test_read_only_toolset_lists_only_read_tools(tmp_path):
    names = set(_fs(tmp_path, read_only=True).get_toolset().tools)
    assert names == READ_TOOLS


def test_default_toolset_keeps_write_tools(tmp_path):
    assert WRITE_TOOLS <= set(_fs(tmp_path).get_toolset().tools)


def test_read_tools_still_work_when_read_only(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def handler():\n    return 1\n")
    fs = _fs(tmp_path, read_only=True).get_toolset()
    assert "def handler" in str(_run(fs.read_file("src/app.py")))
    assert "app.py" in str(_run(fs.list_directory("src")))
    assert "app.py" in str(_run(fs.search_files("handler")))
    assert "app.py" in str(_run(fs.find_files("**/*.py")))


@pytest.mark.parametrize(
    "call",
    [
        lambda fs: fs.write_file("app.py", "changed\n"),
        lambda fs: fs.edit_file(
            "app.py", [{"old_text": "original", "new_text": "changed"}]
        ),
        lambda fs: fs.create_directory("new"),
    ],
)
def test_write_methods_refuse_even_when_called_directly(tmp_path, call):
    (tmp_path / "app.py").write_text("original\n")
    fs = _fs(tmp_path, read_only=True).get_toolset()
    with pytest.raises(Exception, match="read-only"):
        _run(call(fs))
    assert (tmp_path / "app.py").read_text() == "original\n"
    assert not (tmp_path / "new").exists()


def _spec(tmp_path: Path, filesystem: dict) -> Path:
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump({"name": "x", "filesystem": filesystem}))
    return path


def test_spec_reads_read_only(tmp_path):
    config = _spec_filesystem_config(_spec(tmp_path, {"read_only": True}))
    assert config == {"read_only": True}
    assert _spec_filesystem_config(_spec(tmp_path, {"read_only": False})) is None


def test_spec_rejects_a_mistyped_read_only(tmp_path):
    with pytest.raises(ValueError, match="read_only"):
        _spec_filesystem_config(_spec(tmp_path, {"read_only": "yes"}))


def _leaf_fs(tmp_path: Path, leaf_filesystem: dict | None, parent: dict | None):
    from paf.capabilities.subagents import load_leaf

    spec = {"name": "reader", "model": "test", "instructions": "test"}
    if leaf_filesystem is not None:
        spec["filesystem"] = leaf_filesystem
    (tmp_path / "reader.yaml").write_text(yaml.safe_dump(spec))
    leaf = load_leaf(
        "reader",
        store=None,
        filesystem_config=parent,
        spec_directory=tmp_path,
        project_root=tmp_path,
    )
    caps = leaf.agent.root_capability.capabilities
    return next(cap for cap in caps if type(cap).__name__ == "FileSystem")


def test_leaf_spec_can_be_read_only(tmp_path):
    assert _leaf_fs(tmp_path, {"read_only": True}, None).read_only is True
    assert _leaf_fs(tmp_path, None, None).read_only is False


def test_leaf_cannot_turn_off_a_read_only_parent(tmp_path):
    fs = _leaf_fs(tmp_path, {"read_only": False}, {"read_only": True})
    assert fs.read_only is True


def test_shipped_code_reviewer_is_read_only_and_secret_blind(tmp_path):
    from paf.capabilities.subagents import load_leaf

    (tmp_path / "app.py").write_text("def handler():\n    return 1\n")
    (tmp_path / ".env").write_text("API_KEY=canary\n")
    leaf = load_leaf(
        "code_reviewer_subagent",
        store=None,
        filesystem_config=None,
        project_root=tmp_path,
    )
    caps = leaf.agent.root_capability.capabilities
    fs = next(cap for cap in caps if type(cap).__name__ == "FileSystem")
    toolset = fs.get_toolset()
    assert set(toolset.tools) == READ_TOOLS
    assert "def handler" in str(_run(toolset.read_file("app.py")))
    # Without deny_secret_files, .env is only write-protected and reads fine.
    with pytest.raises(Exception, match="denied by pattern"):
        _run(toolset.read_file(".env"))
