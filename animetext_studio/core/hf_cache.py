"""What is actually on disk under the Hugging Face cache, as opposed to what the hub believes.

    >>> from animetext_studio.core import hf_cache
    >>> hf_cache.inspect_file("deepghs/AnimeText_yolo", "yolo12m_animetext/model.onnx").describe()
    'yolo12m_animetext/model.onnx: complete | 80,709,725 bytes'

Why this module exists
----------------------

The operator ran a real job on their own machine. The app said "model onnxruntime cannot
open session for weights yolo12m_animetext: [E0001] Error parsing node..."; and the reason,
found afterwards, was that the file it pointed at was 44 KB of metadata and no weights had ever
been downloaded -- not once, in any model, on that machine.

Every layer above the disk reported the model as present:

``huggingface_hub.try_to_load_from_cache()``
    returns the snapshot path, because a snapshot path exists -- it does not look behind the
    symlink. It returned a path on that machine, all the way through the failure.
``huggingface_hub``\'s download loop
    wrote a ref, a snapshot directory and a ``.no_exist`` marker on the way to a 401, and
    considers the repo "known" from then on.
``imgutils``, then our own engine
    accepted the path, tried to read it, and reported the resulting parse error, which is a
    description of the metadata, not of the problem.

So: the filesystem is the only source of truth (decision D111), and this is the module that
reads it. It also repairs -- ``clean_stale`` removes the *belief* (the snapshot entry, the stub
blob, the ``.no_exist`` marker) so a retry starts from nothing, and it never removes a partial
download silently (D112, D113), because those are exactly what "offer to finish the download"
needs to find.

The layout relied upon
----------------------

    <cache>/models--<org>--<repo>/
        refs/<rev>                     the revision this checkout points at
        snapshots/<rev>/<path>         a symlink, relative to itself, to ../../blobs/<etag>
        blobs/<etag>                   the content, once complete
        blobs/<etag>.<uid>.incomplete  a download that stopped halfway
        blobs/<etag>.metadata          header cache (size, etag) for the blob
        .no_exist/<rev>/<path>         "hub was told this file does not exist"

Two details have caused bugs here and are worth stating: a snapshot symlink is stored relative
to its own directory, so it must be resolved with ``os.readlink`` plus the link's parent and not
with ``Path.resolve()``, which resolves against the process cwd and so reports every symlink in
the cache as dangling while the bytes sit right there; and a partial is named after the *blob*,
not after the filename, so the only way to attribute it to a file is through the etag.
"""
from __future__ import annotations

import os
import re
import socket
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "ABSENT",
    "COMPLETE",
    "MIN_MODEL_BYTES",
    "PARTIAL",
    "STALE",
    "FileState",
    "clean_stale",
    "cache_root",
    "inspect_file",
    "inspect_variant",
    "repo_dir",
]

#: Smallest file that can be the weights of a detection model. Nothing legitimate is between 0
#: and this: an LFS pointer is ~130 bytes, an empty file 0.
MIN_MODEL_BYTES = 1 << 20

#: ``MIN_MODEL_BYTES`` judges weight files. The sidecars beside them are genuinely tiny --
#: ``model_type.json`` is 26 bytes and correctly so -- so measuring one against a weight file's
#: floor manufactures a fault. A real one is a few tens of bytes; a stub left by a failed
#: download is 0, and a pointer is caught by its own header either way.
WEIGHT_SUFFIXES = (".onnx", ".pt", ".pth", ".bin", ".safetensors", ".tflite", ".plan")

#: What ``huggingface_hub`` writes when the real content is in Git LFS and it did not follow it.
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"

_INCOMPLETE_SUFFIX = ".incomplete"

COMPLETE = "complete"
PARTIAL = "partial"
STALE = "stale_metadata"
ABSENT = "absent"


def hf_home() -> Path:
    """The folder huggingface puts everything under -- ``HF_HOME``, or the platform default.

    The hub cache is ``hf_home()/hub`` and the token from ``huggingface-cli login`` is
    ``hf_home()/token``, so both this and :mod:`animetext_studio.core.hf_token` need it.
    """
    env = os.environ.get("HF_HOME")
    if env:
        return Path(env).expanduser()
    return Path(os.environ.get("USERPROFILE") or os.path.expanduser("~")) / ".cache" / "huggingface"


def cache_root(cache_dir: str | os.PathLike[str] | None = None) -> Path:
    """Where the hub keeps what it downloaded -- the same answer ``huggingface_hub`` gives."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env:
        return Path(env).expanduser()
    return hf_home() / "hub"


def repo_dir(repo_id: str, cache_dir: str | os.PathLike[str] | None = None) -> Path:
    return cache_root(cache_dir) / ("models--" + repo_id.replace("/", "--"))


@dataclass(frozen=True)
class FileState:
    """One file, as the disk describes it."""

    repo_id: str
    filename: str
    state: str
    #: The snapshot entry: the hub's *claim* that we have this file, whether or not it is true.
    link: Path | None = None
    #: The content, if there is any.
    blob: Path | None = None
    size: int = 0
    pointer: bool = False
    #: What the manifest says the size should be, when we know it.
    expected: int | None = None
    #: Our own partials, named after the blob's etag, so attributable to this file.
    incomplete: tuple[tuple[str, int], ...] = ()
    #: The repo's partials that we could not attribute to a file, for the offer path.
    repo_incomplete: tuple[tuple[str, int], ...] = ()
    markers: tuple[Path, ...] = ()

    @property
    def usable(self) -> bool:
        return self.state == COMPLETE

    @property
    def claim_to_have_it(self) -> bool:
        """Whether the hub would hand a caller a path for this file. That is the bug."""
        return self.link is not None or bool(self.markers)

    def describe(self) -> str:
        if self.state == COMPLETE:
            return f"{self.filename}: complete | {self.size:,} bytes"
        if self.state == PARTIAL:
            sizes = ", ".join(f"{s:,}" for _, s in (self.incomplete + self.repo_incomplete))
            return f"{self.filename}: partial | {sizes} bytes waiting to be finished"
        if self.state == STALE:
            what = ("is only a Git LFS pointer" if self.pointer
                    else "is an empty file" if self.link is not None and self.size == 0
                    and self.blob is not None
                    else f"holds {self.size:,} bytes where {self.expected:,} are expected"
                    if self.expected and self.size
                    else f"holds {self.size:,} bytes where a weight file needs "
                         f"measurably more" if self.size
                    else "points at a blob that was never written -- no bytes are there")
            return (f"{self.filename}: STALE METADATA | the cache has a snapshot entry that "
                    f"{what}, and the hub would still hand that path to a caller as the model")
        return f"{self.filename}: absent | nothing in the cache for it"

    def to_dict(self) -> dict[str, object]:
        return {
            "file": self.filename,
            "state": self.state,
            "bytes": self.size,
            "expected_bytes": self.expected,
            "pointer": self.pointer,
            "partial": [size for _, size in (self.incomplete + self.repo_incomplete)],
            "stale_metadata": self.state == STALE,
            "path": str(self.blob or self.link) if (self.link or self.blob) else None,
        }


def _believed_path(link: Path, repo: Path | None = None,
                   cache: Path | None = None) -> tuple[Path | None, Path | None]:
    """Follow a snapshot entry to whatever content it stands for.

    The target is relative and its number of ``..`` depends on how deep the filename sits
    below the revision directory (``../../blobs/x`` for a top-level file, ``../../../blobs/x``
    for ``variant/model.onnx``), the blob store is per-repo, and for a Xet-backed file the
    repo blob is itself a link into a shared content store. Recomputing that arithmetic here
    is exactly how a reader ends up declaring a real 80 MB file missing, so every base the
    bytes could plausibly live under is tried and the filesystem decides (D111). A target
    that exists under no base is a dangling belief -- the state worth reporting.
    """

    if not (link.is_symlink() or link.exists()):
        return None, None
    if not link.is_symlink():
        return link, (link if link.is_file() else None)
    try:
        raw = Path(os.readlink(link))
    except OSError:
        return link, None
    if raw.is_absolute():
        return link, (raw if raw.is_file() else None)

    candidates = [Path(os.path.normpath(link.parent / raw))]
    name = raw.name
    if repo is not None:
        candidates.append(repo / "blobs" / name)
    if cache is not None:
        candidates.append(cache / "blobs" / name)
    for cand in candidates:
        try:
            if cand.is_file():
                return link, cand
        except OSError:
            continue
    return link, None


def _head_revision(repo: Path) -> str | None:
    """The revision ``refs/`` points at, when the cache was told one."""
    try:
        heads = sorted((repo / "refs").glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return None
    for head in heads:
        try:
            if head.is_file() and (text := head.read_text(encoding="utf-8").strip()):
                return text
        except OSError:
            continue
    return None


def inspect_file(
    repo_id: str,
    filename: str,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    revisions: tuple[str, ...] = (),
    min_bytes: int | None = None,
    expect_bytes: int | None = None,
) -> FileState:
    """Describe ``repo_id/filename`` by walking the cache directory, never by asking the hub.

    ``min_bytes`` is the size below which content is not what this file should be. Left unset it
    is the weight-file floor for a weight file and nothing for any other, because the only size
    fault a 26-byte JSON can have is to be empty. ``expect_bytes`` is stronger: where the
    manifest states a size, anything but that size is not the file, however big it is.
    """

    if min_bytes is None:
        weight = Path(filename).suffix.lower() in WEIGHT_SUFFIXES
        min_bytes = MIN_MODEL_BYTES if weight else 0

    def out(state: str, **kwargs) -> FileState:
        return FileState(repo_id=repo_id, filename=filename, state=state, **kwargs)

    repo = repo_dir(repo_id, cache_dir)
    if not repo.is_dir():
        return out(ABSENT)

    revisions = tuple(revisions)
    if (head := _head_revision(repo)) and head not in revisions:
        revisions = (*revisions, head)
    snapshots = repo / "snapshots"
    try:
        on_disk = sorted((d.name for d in snapshots.glob("*") if d.is_dir()), reverse=True)
    except OSError:
        on_disk = []
    wanted = [r for r in revisions if r in on_disk]
    wanted += [r for r in on_disk if r not in wanted]

    link = blob = None
    revision = None
    for revision in wanted:
        link, blob = _believed_path(snapshots / revision / filename, repo=repo,
                                    cache=cache_root(cache_dir))
        if link is not None:
            break
    else:
        link = blob = None

    etag = (link and link.is_symlink() and Path(os.readlink(link)).name) or \
           (blob and blob.name) or ""
    # A partial sits beside the blob it belongs to, and a blob lives either per-repo (the
    # current layout) or at the hub root (older layouts, and what a hand-built cache does).
    # Looking in one place only is how a real interrupted download reads as "no partial here"
    # -- the same class of mistake as trusting the snapshot entry.
    mine, others = [], []
    parts: list[Path] = []
    seen_parts: set[str] = set()
    for store in (repo / "blobs", cache_root(cache_dir) / "blobs"):
        try:
            found = sorted(store.glob(f"*{_INCOMPLETE_SUFFIX}"))
        except OSError:
            continue
        for part in found:
            if part.name not in seen_parts:
                seen_parts.add(part.name)
                parts.append(part)
    for part in parts:
        try:
            item = (part.name, part.stat().st_size)
        except OSError:
            continue
        # A partial is named ``<etag>.<uid>.incomplete``, so the etag is the only
        # thing tying it to a file. Without one, say the repo has a partial rather
        # than promise that it is this file's.
        if etag and part.name.startswith(etag + "."):
            mine.append(item)
        else:
            others.append(item)

    markers: tuple[Path, ...] = ()
    if (repo / ".no_exist").is_dir():
        # Markers mirror the filename's own path under a revision, and hub consults
        # them before ever asking the server again - so they are part of the belief
        # a repair has to remove, or the retry would keep being refused.
        markers = tuple(sorted((repo / ".no_exist").glob(f"*/{filename}")))

    common = {"link": link, "blob": blob, "markers": markers}

    if blob is not None:
        size = blob.stat().st_size
        pointer = 0 < size <= 4096 and blob.read_bytes().startswith(LFS_POINTER_PREFIX)
        right_size = size >= min_bytes and (expect_bytes is None or size == expect_bytes)
        if not right_size and mine:
            # Bytes arrived and stopped short, with our own unfinished download beside them.
            # That is a download to finish, not a false claim to delete, and the two get
            # opposite treatments everywhere downstream (D113).
            return out(PARTIAL, size=size, pointer=pointer, expected=expect_bytes,
                       incomplete=tuple(mine), repo_incomplete=tuple(others), **common)
        if right_size:
            # The file is here. Partials are still reported, because an unfinished download
            # beside a complete file is something the operator should be offered rather than
            # left to wonder about -- and it is a fact about the cache, not a verdict on this
            # file, so it does not change the state.
            return out(COMPLETE, size=size, pointer=pointer, expected=expect_bytes,
                       incomplete=tuple(mine), repo_incomplete=tuple(others), **common)
        return out(STALE, size=size, pointer=pointer, expected=expect_bytes, **common)
    if mine or others:
        return out(PARTIAL, incomplete=tuple(mine), repo_incomplete=tuple(others), **common)
    if link is not None or markers:
        # A snapshot entry, or a "does not exist" marker, with no bytes: the hub
        # will answer a query about this file without going to the network.
        return out(STALE, **common)
    return out(ABSENT, **common)


BUNDLED_FILES = ("model.onnx", "model_type.json", "threshold.json")


def inspect_variant(
    repo_id: str,
    model_name: str,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    files: tuple[str, ...] = BUNDLED_FILES,
    expect: dict[str, int] | None = None,
) -> list[FileState]:
    expect = expect or {}
    return [
        inspect_file(repo_id, f"{model_name}/{file}", cache_dir=cache_dir,
                     expect_bytes=expect.get(f"{model_name}/{file}"))
        for file in files
    ]


def hub_reachable(timeout: float = 3.0) -> bool:
    """Whether the hub could be reached at all, right now.

    Deliberately weak: it resolves the host and stops. Used only to decide whether to *offer*
    a download -- a False here destroys nothing, a True only means trying is worth the second.
    ``HF_HUB_OFFLINE`` is obeyed, and a custom ``HF_ENDPOINT`` is probed rather than assumed.
    """
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        return False
    endpoint = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
    host = endpoint.split("//")[-1].split("/")[0]
    if not host:
        return False
    try:
        socket.setdefaulttimeout(timeout)
        socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
        return True
    except OSError:
        return False
    finally:
        socket.setdefaulttimeout(None)


def hub_is_offline(cache_dir: str | os.PathLike[str] | None = None) -> bool:
    """Whether we have any evidence of ever having reached the hub.

    A ``.no_exist`` marker can only be written by an answer, so a cache that has one did talk to
    the server and was refused. A cache with a directory and no answer in it means the request
    never got a reply -- which is what a dead network looks like, and the one case where
    re-asking the hub would only waste the operator's time.
    """

    root = cache_root(cache_dir)
    if not root.is_dir():
        return True
    try:
        repos = [d for d in root.iterdir() if d.is_dir() and d.name.startswith("models--")]
    except OSError:
        return True
    if not repos:
        return True
    for repo in repos:
        try:
            if any((repo / ".no_exist").glob("**/*")):
                return False
        except OSError:
            continue
    return True


def clean_stale(
    states: list[FileState],
    *,
    apply: bool = True,
    drop_incomplete: bool = False,
) -> list[Path]:
    """Remove the *belief* that the weights are there, so a retry downloads from scratch.

    Takes what a partial download leaves behind -- a snapshot symlink pointing at nothing, a
    stub or LFS-pointer blob, a ``.no_exist`` marker that makes hub answer "that file does not
    exist" without asking the server -- and returns the paths it removed (or would have removed,
    with ``apply=False``).

    Never deletes a partial download unless ``drop_incomplete`` is passed: those bytes are the
    thing the offer-to-finish path wants to resume, and quietly discarding the 60 MB someone
    already waited for is not a repair (D112, D113). A complete file is never touched either.
    """

    removed: list[Path] = []

    def drop(path: Path | None) -> None:
        if path is None or not (path.is_symlink() or path.exists()):
            return
        removed.append(path)
        if apply:
            try:
                path.unlink()
            except OSError:
                pass

    for state in states:
        if state.state == COMPLETE:
            continue
        if state.state == PARTIAL and not drop_incomplete:
            continue
        drop(state.link)
        drop(state.blob)
        for marker in state.markers:
            drop(marker)
        if drop_incomplete:
            repo = repo_dir(state.repo_id)
            for name, _size in state.incomplete + state.repo_incomplete:
                drop(repo / "blobs" / name)
    return removed
