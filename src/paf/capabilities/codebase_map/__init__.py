"""Codebase-map capability: extract a codebase map, then search it.

Public surface: the storage records (`Span`, `BlockRef`, `SymbolInfo`, `FileInfo`,
`SearchHit`, `DistilledEntry`), the storage seam (`ArtifactKind`, `StorageService`,
`FlatFileStorage`, `ScanScope`, `index_dir_for_scan_root`), the pointer reader
(`read_block`), the scan driver (`scan_and_write`, `walk_all_files`), the convenience
re-index entry point (`run_codebase_map`, `scan_root=None` → cwd root), the outline
(`build_overview`, `load_overview`), the reference counts (`reference_counts`,
`apply_references`), the token search backend (`build_tokens`, `tokens_rank`), the
BM25 first-pass search (`rank`, `rank_fused`, `LexicalRetrieval`), and the five-tool
capability (`CodebaseMap`, `CodebaseMapToolset`).
"""

from __future__ import annotations

from pathlib import Path

from ._block import BlockRef, Span, read_block
from ._capability import CodebaseMap
from ._graph import apply_references, reference_counts
from ._overview import build_overview, load_overview
from ._rank import rank, rank_fused
from ._retrieval import LexicalRetrieval
from ._scan import ScanInProgressError, scan_and_write, scan_lock, walk_all_files
from ._schema import DistilledEntry, FileInfo, SearchHit, SymbolInfo
from ._store import (
    ArtifactKind,
    FlatFileStorage,
    ScanScope,
    StorageService,
    index_dir_for_scan_root,
)
from ._tokens import build_tokens, tokens_rank
from ._toolset import CodebaseMapToolset


def run_codebase_map(
    scan_root: str | Path | None = None,
    storage: StorageService | None = None,
) -> dict:
    """Re-index a repository: scan, extract, and write all artifacts.

    The simple "just rerun it" entry point (and the CLI / agent-tool backend).
    ``scan_root=None`` (default) resolves to the **current working directory root**;
    pass an explicit path to index a different repo. Returns the small summary dict
    (files_found / extracted / unparsed / skipped / total_symbols / index_dir).
    Holds the scan lock, so it waits for (or raises ``ScanInProgressError``
    after waiting on) another process's scan of the same repo.
    """
    if scan_root is None:
        scan_root = Path.cwd()
    storage = storage or FlatFileStorage()
    with scan_lock(storage, scan_root):
        return scan_and_write(Path(scan_root), storage)


__all__ = [
    # records (schema)
    "BlockRef",
    "Span",
    "SymbolInfo",
    "FileInfo",
    "SearchHit",
    "DistilledEntry",
    # storage seam
    "ArtifactKind",
    "StorageService",
    "FlatFileStorage",
    "ScanScope",
    "index_dir_for_scan_root",
    # pointer reader
    "read_block",
    # scan driver
    "walk_all_files",
    "scan_and_write",
    "scan_lock",
    "ScanInProgressError",
    # convenience re-index entry point (scan_root=None → cwd root)
    "run_codebase_map",
    # overview (navigation start)
    "build_overview",
    "load_overview",
    # references
    "reference_counts",
    "apply_references",
    # token search backend (the search_codebase scorer, locked read-model)
    "build_tokens",
    "tokens_rank",
    # BM25 first-pass search
    "rank",
    "rank_fused",
    "LexicalRetrieval",
    # five-tool ladder (navigation-first read-model)
    "CodebaseMapToolset",
    "CodebaseMap",
]
