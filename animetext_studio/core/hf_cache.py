"""The Hugging Face cache, read from the filesystem instead of from huggingface_hub.

`huggingface_hub.try_to_load_from_cache()` reports what the library *believes* is cached. That
belief is written from HTTP metadata before the bytes land, and it survives a refused (401) or
interrupted transfer: refs, snapshot symlinks and .no_exist markers can all outlive the file they
describe. An operator ran the app against exactly such a cache — 44 KB where 80 MB belonged, a
snapshot directory with nothing in it — and every component upstream of us said the model was
there. This module asks the disk. (Decision D111.)

The cache layout, insofar as we depend on it:

    <root>/models--<org>--<repo>/
        refs/<rev>                     the revision a ref points at
        snapshots/<rev>/<path>         a symlink to ../../blobs/<etag>  (or a real file)
        blobs/<etag>                   the bytes. May be absent, empty, or an LFS pointer.
        blobs/<etag>.metadata          size/etag metadata, written independently of the bytes
        blobs/<etag>.<uid>.incomplete  a partial download, resumable
        .no_exist/<rev>/<path>         "this file does not exist in the repo" - also a belief

We never delete anything the caller has not identified as broken, and we never touch a repo or a
revision we were not asked about.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

#: Smallest file that could plausibly be YOLO weights. The smallest published variant is ~10 MB.
MIN_MODEL_BYTES = 1 << 20

#: First bytes of a Git LFS pointer: what lands when the pointer is fetched but not what it points
#: at. Reads look like a file, sizes look like a file that failed, and onnxruntime calls it a
#: protobuf error.
LFS_POINTER_PREFIX = b"version https://git-lfs"

COMPLETE, PARTIAL, STALE, ABSENT = "complete", "partial", "stale_metadata", "absent"


def cache_root(cache_dir: Optional[str] = None) -> Path:
    """Where huggingface_hub keeps its cache, resolved the same way the library does."""
    if cache_dir:
        return Path(cache_dir).expanduser()
    env = os.environ.get("HF_HUB_CACHE")
    if env:
        return Path(env).expanduser()
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def repo_dir(repo_id: str, cache_dir: Optional[str] = None) -> Path:
    return cache_root(cache_dir) / ("models--" + repo_id.replace("/", "--"))


def _looks_like_pointer(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(len(LFS_POINTER_PREFIX)).startswith(LFS_POINTER_PREFIX)
    except OSError:
        return False


def _bytes_at(path: Path) -> int:
    """Size of the real bytes behind `path`, following one symlink; 0 if there is nothing."""
    try:
        target = Path(os.readlink(path)) if path.is_symlink() else path
        if not target.is_absolute():
            target = path.parent / target
        return target.stat().st_size if target.exists() else 0
    except OSError:
        return 0


@dataclass
class FileState:
    """One file's state according to the disk, with everything a report or a repair needs."""

    filename: str
    state: str
    blob: Optional[Path] = None            # where the bytes are supposed to be
    link: Optional[Path] = None            # the snapshot symlink, if one exists
    bytes_on_disk: int = 0
    incomplete: list = field(default_factory=list)   # (path, bytes) pairs, this file's
    repo_incomplete: list = field(default_factory=list)   # same repo, etag not yet known
    markers: list = field(default_factory=list)      # .no_exist marker paths
    pointer: bool = False

    @property
    def usable(self) -> bool:
        return self.state == COMPLETE

    def describe(self) -> str:
        if self.state == COMPLETE:
            return f"{self.filename}: {self.bytes_on_disk:,} bytes on disk"
        bits = [f"{self.filename}: {self.state}"]
        if self.bytes_on_disk:
            bits.append(f"{self.bytes_on_disk:,} bytes where a model belongs")
        if self.pointer:
            bits.append("the file is a Git LFS pointer, not weights")
        for path, size in self.incomplete:
            bits.append(f"a {size:,}-byte partial download is waiting to be finished")
        if self.repo_incomplete and not self.incomplete:
            total = sum(size for _, size in self.repo_incomplete)
            bits.append(f"a {total:,}-byte partial download of this repo is waiting to be "
                        "finished")
        if self.markers:
            bits.append("the cache has marked this file as not existing in the repo")
        if self.link is not None and not self.bytes_on_disk:
            bits.append(f"metadata points at {self.link.name} but no bytes are there")
        return "; ".join(bits)


def inspect_file(repo_id: str, filename: str, *, cache_dir: Optional[str] = None,
                 revisions: Optional[Iterable[str]] = None,
                 min_bytes: int = MIN_MODEL_BYTES) -> FileState:
    """What the disk says about `filename` in `repo_id` - ignoring what the library believes."""
    root = repo_dir(repo_id, cache_dir)
    rel = Path(filename)
    link = None
    revs = list(revisions) if revisions else []
    if not revs and (root / "refs").is_dir():
        revs = [r.read_text().strip() for r in (root / "refs").glob("*") if r.is_file()]
    if not revs and (root / "snapshots").is_dir():
        revs = [d.name for d in (root / "snapshots").iterdir() if d.is_dir()]
    for rev in revs:
        candidate = root / "snapshots" / rev / rel
        if candidate.is_symlink() or candidate.exists():
            link = candidate
            break

    state = FileState(filename=filename, state=ABSENT)
    if link is not None:
        state.link = link
        if link.is_symlink():
            # Resolve against the link's own directory. Path.resolve() would use the process's
            # working directory, and huggingface_hub's links are relative ("../../blobs/<etag>"
            # from a nested filename means three levels up, not two), so the cwd answer is a
            # plausible path that has nothing to do with the cache.
            raw = Path(os.readlink(link))
            state.blob = Path(os.path.normpath(str(raw if raw.is_absolute()
                                                   else link.parent / raw)))
        else:
            state.blob = link
        state.bytes_on_disk = _bytes_at(link)

    # A partial transfer. huggingface_hub names these by the blob's etag
    # (`blobs/<etag>.<uid>.incomplete`), never by the filename, so a partial can only be tied to a
    # specific file once the etag is known - which it is as soon as a snapshot entry exists, and
    # not before. Unattributed ones are still reported: the repo directory is ours, and a
    # half-fetched 80 MB file is exactly what the offer-to-finish path exists for.
    if (root / "blobs").is_dir():
        etag = state.blob.name if state.blob is not None else None
        found = (sorted((root / "blobs").glob(f"{etag}.*.incomplete")) if etag else
                 sorted((root / "blobs").glob("*.incomplete")))
        for part in found:
            try:
                (state.incomplete if etag else state.repo_incomplete).append(
                    (part, part.stat().st_size))
            except OSError:
                continue
        state.markers = [m for m in (root / ".no_exist").glob("*/" + str(rel))
                         if m.exists() or m.is_symlink()]

    if state.bytes_on_disk >= min_bytes and not (
            state.blob is not None and _looks_like_pointer(state.blob)):
        state.state = COMPLETE
    elif state.blob is not None and state.blob.exists():
        state.pointer = _looks_like_pointer(state.blob)
        state.state = PARTIAL if state.incomplete else STALE
    elif state.incomplete or state.repo_incomplete:
        state.state = PARTIAL
    elif link is not None or state.markers:
        state.state = STALE                      # metadata with nothing behind it: the D111 case
    else:
        state.state = ABSENT                     # never heard of, which is not the same as broken
    return state


def broken_files(states: Iterable[FileState]) -> list:
    return [s for s in states if s.state in (PARTIAL, STALE)]


def clean_stale(states: Iterable[FileState], *, apply: bool = True,
                drop_incomplete: bool = False) -> list:
    """Remove the metadata and bad bytes that make a failed download look like a finished one.

    `drop_incomplete` defaults to False, and that default is a decision rather than caution for its
    own sake: a half-downloaded 80 MB file is worth finishing, not throwing away, which is road (b)
    of the recovery design. Only a caller that has decided to start the transfer over says so.

    Returns the paths acted on. Refuses to touch anything `complete`. Callers report these paths:
    silently deleting from a user's cache is precisely the thing this app should never do without
    saying so.
    """
    removed: list = []
    for state in states:
        if state.state == COMPLETE:
            continue
        # Everything here was recorded by inspect_file, which already scoped it to this repo and
        # this filename. A repair should not re-derive paths: that is how the wrong file gets
        # chosen.
        victims = []
        if state.link is not None:
            victims.append(state.link)
        if state.blob is not None and state.bytes_on_disk < MIN_MODEL_BYTES:
            victims.append(state.blob)
            victims.append(state.blob.with_name(state.blob.name + ".metadata"))
        if drop_incomplete:
            victims += [p for p, _ in state.incomplete] + [p for p, _ in state.repo_incomplete]
        victims += list(state.markers)
        for path in victims:
            try:
                resolved = Path(path)
                if not resolved.exists() and not resolved.is_symlink():
                    continue
                if not apply:
                    removed.append(resolved)
                    continue
                resolved.unlink()
                removed.append(resolved)
            except OSError:
                continue
    return removed



