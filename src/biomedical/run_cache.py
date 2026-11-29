"""Provenance and atomic writes shared by the two experiment CLIs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, data: dict, *, create_only: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        if create_only:
            os.link(temporary, path)
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def bind_settings(path: Path, identity: dict) -> None:
    """Publish a single immutable identity, including for simultaneous first writers."""
    if not path.exists():
        try:
            write_json(path, identity, create_only=True)
            return
        except FileExistsError:
            pass
    if json.loads(path.read_text(encoding="utf-8")) != identity:
        raise ValueError(f"{path}: different dataset or run configuration. Choose a separate run directory.")


def bind_run(directory: Path, dataset_hash: str, *, source_run: Path | None = None, read_only: bool = False) -> None:
    """A cache directory belongs to one ordered dataset and one placement source."""
    manifest = directory / "run_manifest.json"
    identity = {"dataset_sha256": dataset_hash}
    if source_run is not None:
        identity["source_run"] = str(source_run.resolve())
    if read_only and not manifest.exists():
        return  # Legacy source archives have per-record IDs but no manifest.
    bind_settings(manifest, identity)


def check_record(data: dict, conversation_id: str, path: Path) -> None:
    cached_id = data.get("conversation_id") or data.get("conversation", {}).get("id")
    if cached_id != conversation_id:
        raise ValueError(f"{path}: expected conversation {conversation_id!r}, found {cached_id!r}.")


def check_settings(saved: dict, requested: dict, keys: tuple[str, ...], path: Path) -> None:
    for key in keys:
        if key in saved and saved[key] != requested.get(key):
            raise ValueError(f"{path}: cached {key}={saved[key]!r} differs from requested {requested.get(key)!r}. Use a separate run directory.")
