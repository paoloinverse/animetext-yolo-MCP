"""Analysis results, kept per page — in memory, and on disk when asked.

The window used to own exactly one result (`MainWindow._result`), which made two everyday
movings destructive: clicking another file in the browser dropped the analysis of the page
you were looking at, and a batch kept only the last page it finished. Both are the same
missing concept — a result belongs to *its* page, and the window shows one page — so this
module is the map from page to result, and the window keeps only the invariant that what is
on screen belongs to what is on screen.

The disk half is the same map, extended: a finished run can be committed as a plain result
document (the schema the CLI and MCP already publish), and a page clicked later can have its
result read back from one. Nothing app-specific is written into the document, which is why
a file produced by `--headless`, by an MCP `save_result`, or by a run last Tuesday all load
the same way. Recall is therefore by *content*, not by filename luck: a candidate file is
accepted when it validates and names the same image, and `image.sha256` says whether the
page has changed underneath the analysis since.

Overwriting is the part that can cost somebody data, so it is a policy rather than a habit:
`ours` (the default) replaces a result document this app wrote for that same image, and
refuses to touch anything else that happens to share the name, filing the new result beside it
under a timestamped name instead.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Union

from .config import ResultsConfig
from .types import ErrorCode, PipelineResult, StudioError

__all__ = ["Entry", "WriteResult", "ResultStore", "TIMESTAMP_FORMAT",
           "RESULTS_DIR_ENV"]

TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S"

#: One place to say "results go here on this machine", the way `ANIMETEXT_MODELS_DIR` says it
#: for the weights: honoured by every door — including a server started as a subprocess — and
#: by the doctor that reports the folder, so the two can never disagree.
RESULTS_DIR_ENV = "ANIMETEXT_RESULTS_DIR"

#: What `write()` did, in the words the status bar uses.
SAVED, REPLACED, KEPT_BOTH, SKIPPED, FAILED = ("saved", "replaced", "kept both",
                                               "skipped", "failed")


def _stem(path: Union[str, Path]) -> str:
    return Path(str(path)).stem or "result"


def _name(path: Union[str, Path]) -> str:
    return Path(str(path)).name or "image"


@dataclass(frozen=True)
class Entry:
    """One page's result, plus what this module knows about its life on disk."""

    path: str                       # the image it came from, as the window named it
    result: PipelineResult
    saved_to: Optional[str] = None  # the file it was written to, when it has been
    origin: str = "run"             # "run" | "memory" | "disk"
    #: The page on disk no longer hashes to what the document recorded: the analysis is of
    # an earlier version of the file. Reported, never hidden, and never a reason to withhold.
    stale: bool = False

    @property
    def analysed_at(self) -> str:
        return self.result.created_at


@dataclass(frozen=True)
class WriteResult:
    """One committed file: where it went and whether an older file was spared."""

    path: str
    target: str
    action: str
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.action in (SAVED, REPLACED, KEPT_BOTH)


def _timestamped(body: str, stamp: str) -> str:
    """`page.json` -> `page-20261202-143015.json`, keeping the extension where it was."""

    if body.lower().endswith(".json"):
        return f"{body[:-5]}-{stamp}.json"
    return f"{body}-{stamp}"


def file_sha256(path: Union[str, Path], limit: Optional[int] = None) -> Optional[str]:
    """Hash of a file, or None when it cannot be read. `limit` caps the size (never used
    to skip: a file over the cap is simply not comparable)."""

    try:
        digest = hashlib.sha256()
        with open(str(path), "rb") as handle:
            read = 0
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                read += len(chunk)
                if limit is not None and read > limit:
                    return None
        return digest.hexdigest()
    except OSError:
        return None


class ResultStore:
    """`image path -> result`, with an optional file for each pair."""

    def __init__(self, settings: Optional[ResultsConfig] = None, *,
                 project_root: Optional[Path] = None,
                 clock: Optional[object] = None) -> None:
        self.settings = settings or ResultsConfig()
        self.root = Path(project_root) if project_root else Path.cwd()
        self._clock = clock or time.localtime
        self._entries: "dict[str, Entry]" = {}

    # -- the map ------------------------------------------------------------

    @staticmethod
    def key(path: Union[str, Path]) -> str:
        """One identity per file, however it was spelled (`./p.png` == `p.png`)."""

        raw = str(path)
        try:
            return str(Path(raw).expanduser().resolve())
        except OSError:                                  # a name the OS will not take
            return str(Path(raw).expanduser())

    def remember(self, path: Union[str, Path], result: PipelineResult, *,
                 saved_to: Optional[str] = None, origin: str = "run") -> Entry:
        entry = Entry(self.key(path), result, saved_to=saved_to, origin=origin)
        self._entries[entry.path] = entry
        return entry

    def get(self, path: Union[str, Path]) -> Optional[Entry]:
        return self._entries.get(self.key(path))

    def recall(self, path: Union[str, Path]) -> Optional[Entry]:
        """The page's result: in memory if we have it, otherwise the file we (or a run)
        wrote for it. None means "never analysed, or its file is gone"."""

        key = self.key(path)
        found = self._entries.get(key)
        if found is not None:
            return replace(found, stale=self._changed_since(found))
        if not self.settings.recall:
            return None
        target = self.find_on_disk(path)
        if target is None:
            return None
        result = self.read(target)
        if result is None:
            return None
        entry = self.remember(path, result, saved_to=str(target), origin="disk")
        return replace(entry, stale=self._changed_since(entry))

    def paths(self) -> list[str]:
        return list(self._entries)

    def pending(self) -> list[Entry]:
        """Remembered results never written out — what "Save all" is for."""

        return [e for e in self._entries.values() if e.saved_to is None]

    def forget(self, path: Optional[Union[str, Path]] = None) -> int:
        if path is None:
            gone = len(self._entries)
            self._entries.clear()
            return gone
        return 1 if self._entries.pop(self.key(path), None) is not None else 0

    def mark_saved(self, path: Union[str, Path], target: Union[str, Path]) -> None:
        key = self.key(path)
        found = self._entries.get(key)
        if found is not None:
            self._entries[key] = replace(found, saved_to=str(target))

    def _changed_since(self, entry: Entry) -> bool:
        """True when the file on disk no longer matches what the document recorded."""

        recorded = entry.result.image.sha256
        if not recorded:
            return False
        now = file_sha256(entry.path)
        return now is not None and now != recorded

    # -- filenames ----------------------------------------------------------

    def target_for(self, path: Union[str, Path], *, timestamp: bool = False,
                   model: str = "") -> Path:
        """Where this page's result file goes, named by the operator's format.

        `save_dir` carries the philosophy: `beside` keeps the document next to its page,
        `subdir` collects a folder's documents in one folder inside it, and any other value
        is a directory of its own (relative to the project, `~/` accepted) for people who
        want results away from their scans. `timestamp` forces the collision-proof name
        that `write()` otherwise applies only when it has to keep somebody's older file.
        """

        image = Path(str(path)).expanduser()
        settings = self.settings
        fmt = (settings.filename_format or "{stem}").strip() or "{stem}"
        stamp = time.strftime(TIMESTAMP_FORMAT, self._clock())     # type: ignore[arg-type]
        try:
            body = fmt.format(stem=_stem(image), name=_name(image), timestamp=stamp,
                              model=model or "animetext", ext="json")
        except (KeyError, IndexError, ValueError) as exc:
            raise StudioError(
                ErrorCode.INVALID_ARGUMENT,
                f"results.filename_format {fmt!r} is not usable ({exc}); the name may use "
                "{stem} {name} {timestamp} {model} and plain text",
                {"expected": "a name using any of {stem} {name} {timestamp} {model}"},
            ) from None
        body = (body or _stem(image)).strip()
        if not body.lower().endswith(".json"):
            body += ".json"
        target_dir = self.directory_for(image)
        # A format that already carries {timestamp} is collision-proof by itself; stamping
        # it again would produce a name with the same second in it twice.
        forced = timestamp and stamp not in body
        name = _timestamped(body, stamp) if forced else body
        return target_dir / name

    def directory_for(self, image: Union[str, Path]) -> Path:
        # `ANIMETEXT_RESULTS_DIR` wins over the config, exactly as `ANIMETEXT_MODELS_DIR`
        # does over `paths.models_dir`: one place to say "results go here on this machine",
        # honoured by every door including a server started as a subprocess.
        mode = (os.environ.get(RESULTS_DIR_ENV) or self.settings.save_dir
                or "beside").strip()
        parent = Path(str(image)).expanduser().parent or Path(".")
        if mode in ("", "beside", "."):
            return parent
        if mode == "subdir":
            name = (self.settings.subdir_name or "animetext").strip() or "animetext"
            return parent / name
        candidate = Path(mode).expanduser()
        if not candidate.is_absolute():
            candidate = self.root / candidate
        return candidate

    # -- reading and writing ------------------------------------------------

    def read(self, target: Union[str, Path]) -> Optional[PipelineResult]:
        """A result document from disk, or None when it is not one.

        A file that does not parse, or parses into something that is not a result document
        this app understands, is a file we know nothing about — not a broken result. The
        caller says "no result for this page" and the operator's own JSON stays untouched.
        """

        try:
            data = json.loads(Path(str(target)).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        try:
            return PipelineResult.from_dict(data)
        except (StudioError, KeyError, TypeError, ValueError):
            return None

    def find_on_disk(self, path: Union[str, Path]) -> Optional[Path]:
        """The file that holds this page's result, whatever name it was given then.

        The name the current format produces is tried first, because that case needs no
        searching. Failing that, the page's folder and the configured results folder are
        searched among filename-shaped candidates only (`<stem>*`, `*<stem>*` — a folder of
        unrelated JSON is not opened file by file), and a candidate counts only when it
        validates *and* names this image inside. Exact hash wins immediately; a document
        for the same page name but different pixels is kept as a fallback, because showing
        an older analysis is better than showing nothing, provided the window says so.
        """

        image = Path(str(path)).expanduser()
        wanted = _name(image)
        now = file_sha256(image)
        try:
            exact = self.target_for(image)
        except StudioError:
            return None
        if exact.is_file() and self._names_page(exact, wanted):
            return exact
        folders: list[Path] = []
        for folder in (self.directory_for(image), image.parent):
            if folder.is_dir() and folder not in folders:
                folders.append(folder)
        candidates: list[Path] = []
        for folder in folders:
            for pattern in (f"{image.stem}*.json", f"*{image.stem}*.json"):
                for candidate in sorted(folder.glob(pattern)):
                    if candidate != exact and candidate.is_file() and candidate not in candidates:
                        candidates.append(candidate)
        older: Optional[Path] = None
        for candidate in candidates:
            recorded = self.read(candidate)
            if recorded is None or recorded.image.file_name != wanted:
                continue
            digest = recorded.image.sha256
            if digest and now and digest != now:
                older = older or candidate           # the right page, older pixels
                continue
            return candidate
        return older

    def _names_page(self, target: Path, file_name: str) -> bool:
        """Does this document describe the page we were asked about?"""

        result = self.read(target)
        return result is not None and result.image.file_name == file_name

    def write(self, path: Union[str, Path], *, result: Optional[PipelineResult] = None,
              target: Optional[Union[str, Path]] = None) -> WriteResult:
        """Commit one page's result. Never silently replaces a file we did not write."""

        entry = self.get(path) if result is None else self.remember(path, result)
        if entry is None or entry.result is None:
            return WriteResult(self.key(path), str(target or ""), FAILED,
                               "nothing analysed for this page")
        chosen = Path(str(target)) if target else self.target_for(
            path, timestamp=False, model=entry.result.detection.model)
        try:
            chosen.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return WriteResult(entry.path, str(chosen), FAILED, f"cannot open folder: {exc}")
        policy = (self.settings.overwrite or "ours").strip().lower()
        action, final = SAVED, chosen
        detail = ""
        if chosen.exists():
            existing = self.read(chosen)
            ours = (existing is not None
                    and existing.image.file_name == entry.result.image.file_name)
            if policy == "always" or (policy != "never" and ours):
                action = REPLACED
                detail = "replaced this page's earlier result" if ours else \
                         "replaced a file we did not write (overwrite=always)"
            elif policy == "never":
                return WriteResult(entry.path, str(chosen), SKIPPED,
                                   "a file is already there (overwrite=never)")
            else:                                # `ours`, and the file is somebody else's
                final = self.target_for(path, timestamp=True,
                                        model=entry.result.detection.model)
                action = KEPT_BOTH
                detail = f"{chosen.name} was not ours, so this went to {final.name}"
        try:
            final.write_text(entry.result.to_json(), encoding="utf-8")
        except OSError as exc:
            return WriteResult(entry.path, str(final), FAILED, f"write failed: {exc}")
        self.mark_saved(entry.path, final)
        return WriteResult(entry.path, str(final), action, detail)

    def write_all(self) -> list[WriteResult]:
        """Every remembered result, committed — the batch's "save all" (P15.3 d)."""

        return [self.write(entry.path, result=entry.result)
                for entry in list(self._entries.values())]
