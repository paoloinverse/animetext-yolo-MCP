"""Decide, before any job is accepted, whether the detection weights are really here.

Why this module exists
----------------------
Every layer above the disk lied at once during a live run. ``hf_hub_download`` had left a
44 KB cache for an 80 MB model: the ref was written, a snapshot entry pointed at a blob that
was never filled, and ``huggingface_hub.try_to_load_from_cache`` answered with that path as
though it were the model. The library's opinion is derived from exactly those entries, so a
download that died mid-flight leaves a hub that believes it has the weights, a frontend that
believes the hub, and an operator who reads "model loaded" and then "could not load model".
Nothing in that chain looks at the bytes.

So this module does not ask anyone. It walks the cache with
:mod:`animetext_studio.core.hf_cache` and treats the filesystem as the only witness (D111).
It runs at startup without being asked, and it never repeats itself: one attempt per file,
and an attempt only when a token is already in hand, because these repos are gated and an
unauthenticated retry is a 401 with extra steps.

What it will and will not do
----------------------------
* Reads the vendored bundle first. If a good copy is in the model store, the backend will
  open that one and the cache is nobody's business -- and a *broken* vendored copy is a
  problem no cache entry can fix, so it is named as its own failure rather than papered over.
* Removes a belief that the bytes do not support -- a dangling snapshot link, a stub or LFS
  pointer blob, a ``.no_exist`` marker -- and reports every path it deleted (D112).
* Leaves a partial download alone and offers to finish it. Deleting the 60 MB somebody
  already waited for is not a repair (D113); ``finish_partial=True`` is how that offer is
  accepted on the operator's behalf.
* Never fetches while offline, and decides "offline" by asking the network, never by noticing
  that the cache is empty. An empty cache on a working machine is not an offline machine --
  treating it as one was the bug that made a working machine report its weights unreachable.
* Believes a download only after re-reading the disk. A returned path with no bytes behind it
  is reported as a refusal, never as a success.
* Keeps the failure classes apart in what it says: no token, a token the repo refused, a repo
  we cannot reach, bytes that stopped arriving, and a file whose size contradicts the manifest.

The one place this module asks for bytes is :func:`_download`. Every test replaces it, which
is also how the tests make the library lie about a download and check that we notice.
"""

from __future__ import annotations

import concurrent.futures
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from . import hf_cache, hf_token

REPO_ID = "deepghs/AnimeText_yolo"
MODEL_FILE = "model.onnx"
#: Sidecars the backend reads beside the weights. Gated too, so they need the same handling,
#: but they are small JSON: no size floor, and their absence is not fatal.
SIDECAR_FILES = ("model_type.json", "threshold.json")
DEFAULT_VARIANTS: tuple[str, ...] = ("yolo12m_animetext",)

#: Per-variant verdicts, in the words the GUI and the CLI both print.
READY = "ready"
MISSING = "missing"
PARTIAL = "partial"
NEEDS_TOKEN = "needs-token"
NEEDS_NETWORK = "needs-network"
DENIED = "denied"
BROKEN_BUNDLE = "broken-bundle"
BROKEN_CACHE = "broken-cache"
FAILED = "failed"

#: Where a verdict's bytes were looked for.
BUNDLE = "bundle"
LOCAL = "local"
CACHE = "cache"
NOWHERE = "nowhere"

__all__ = [
    "REPO_ID", "MODEL_FILE", "SIDECAR_FILES", "DEFAULT_VARIANTS",
    "READY", "MISSING", "PARTIAL", "NEEDS_TOKEN", "NEEDS_NETWORK", "DENIED",
    "BROKEN_BUNDLE", "BROKEN_CACHE", "FAILED",
    "BUNDLE", "LOCAL", "CACHE", "NOWHERE",
    "FileVerdict", "Report", "Migration", "ensure_weights", "expected_sizes",
    "gui_action_for", "migrate_to_local_dir", "screen_lines", "verify_token",
]


# --------------------------------------------------------------------------- the seam


def _download(repo_id: str, filename: str, token: str | None,
              cache_dir: Path | None, progress: Callable[..., Any] | None = None,
              local_dir: Path | None = None,
              revision: str | None = None) -> Path | None:
    """The only network call this module makes. Everything else is the filesystem.

    Returns wherever the library says the file landed, or ``None``. Whether that is a lie is
    the caller's business: it re-reads the disk.
    """

    from huggingface_hub import hf_hub_download

    kwargs: dict[str, Any] = {"repo_id": repo_id, "filename": filename}
    if revision:
        kwargs["revision"] = revision          # the OCR snapshot is pinned; do not drift
    if token:
        kwargs["token"] = token
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)
    elif cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    if progress is not None:
        kwargs["tqdm_class"] = progress
    return Path(hf_hub_download(**kwargs))


def _status_of(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


# --------------------------------------------------------------------------- the disk


def _plain_file_state(path: Path, *, min_bytes: int | None,
                      expect_bytes: int | None = None) -> str:
    """State of an ordinary file -- a vendored or local-folder copy -- by content alone."""

    if not path.is_file():
        return hf_cache.ABSENT
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            head = handle.read(64)
    except OSError:
        return hf_cache.STALE
    if head.startswith(hf_cache.LFS_POINTER_PREFIX):
        return hf_cache.STALE
    if size == 0:
        return hf_cache.STALE
    floor = min_bytes if min_bytes is not None else hf_cache.MIN_MODEL_BYTES
    if size < floor:
        return hf_cache.STALE
    if expect_bytes is not None and size != expect_bytes:
        return hf_cache.STALE
    return hf_cache.COMPLETE


def _filename_for(variant: str, filename: str | None = None) -> str:
    """``<variant>/<file>`` -- the path the repo actually publishes its files at.

    Every file of a variant, the sidecars included, lives inside the variant's directory
    (``yolo12l_animetext/threshold.json``); the repository root holds a README and nothing
    else. Handing this a bare name and getting it back unqualified was enough to make the
    migration report a full cache as empty, because it went looking for a ``model.onnx`` that
    was never at the root of anything.
    """

    return f"{variant}/{filename or MODEL_FILE}"


def expected_sizes(variants: Sequence[str] | None, store: Any = None,
                   *, repo_id: str = REPO_ID) -> dict[str, int]:
    """``{filename in repo: bytes}`` for the files of ``variants`` that the manifest sizes.

    Keyed by the filename *inside the repo*, which is what a cache path is written against.
    The manifest is what turns "a plausible file" into "the file": a 1 MiB floor is a guess a
    1 MiB stub satisfies, and a stub satisfying it is exactly the fault this round exists
    because of (D111). Manifests come in two shapes -- the shipped one lists entries, a
    hand-written one maps filenames -- and the repo path is the tail of ``relpath`` starting
    at the variant directory, because the store groups its files under a project folder.
    """

    out: dict[str, int] = {}
    root = getattr(store, "root", None)
    if root is None:
        return out
    manifest = Path(root) / "MANIFEST.json"
    if not manifest.is_file():
        return out
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    files = data.get("files") if isinstance(data, dict) else None
    pairs: list[tuple[Any, Any]] = []
    if isinstance(files, dict):
        pairs = list(files.items())
    elif isinstance(files, list):
        pairs = [(None, e) for e in files if isinstance(e, dict)]

    wanted = {v for v in (variants or ()) }
    for key, entry in pairs:
        raw = key or entry.get("path") or entry.get("relpath") or entry.get("filename")
        if not isinstance(raw, str) or not raw:
            continue
        parts = Path(raw).parts
        variant = next((p for p in parts if not wanted or p in wanted), None)
        if variant is None:
            continue
        idx = parts.index(variant)
        name = "/".join(parts[idx:])
        if wanted and variant not in wanted:
            continue
        size = entry.get("size", entry.get("bytes"))
        if isinstance(size, int) and size > 0:
            out[name] = size
    return out


# --------------------------------------------------------------------------- verdicts


@dataclass
class FileVerdict:
    """One file: what the disk says, where we looked, and what we did about it."""

    variant: str
    filename: str
    state: str
    where: str = NOWHERE
    action: str | None = None
    size: int = 0
    expected: int | None = None
    note: str = ""

    def line(self) -> str:
        bits = [self.filename, self.state]
        if self.where != NOWHERE:
            bits.append(f"in {self.where}")
        if self.expected and self.size != self.expected:
            bits.append(f"{self.size:,} of {self.expected:,} bytes")
        elif self.size:
            bits.append(f"{self.size:,} bytes")
        if self.action:
            bits.append(self.action)
        return ": ".join(bits)


@dataclass
class Report:
    """The whole startup check: printed, logged, and acted on by the GUI."""

    variants: tuple[str, ...] = ()
    files: list[FileVerdict] = field(default_factory=list)
    states: dict[str, str] = field(default_factory=dict)
    repo_id: str = REPO_ID
    # ``repr=False`` is not decoration: a Report reaches the log, and a debug line or a
    # crash notice that formats it would otherwise print a live token.
    token: str | None = field(default=None, repr=False)
    token_source: str | None = None
    offline: bool = False
    attempted: list[str] = field(default_factory=list)
    cleaned: list[Path] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    denied: list[str] = field(default_factory=list)
    partial: list[str] = field(default_factory=list)
    needs_token: list[str] = field(default_factory=list)
    needs_network: list[str] = field(default_factory=list)
    broken_bundle: list[str] = field(default_factory=list)
    #: Files a fetch would fix, when this run was only asked to look (P13.1). Without this
    #: line a verify-only run ends on the word "absent" and leaves the operator to guess
    #: that `--install-weights` is the sentence that follows it.
    next_step: list[str] = field(default_factory=list)
    #: P17.2: the OCR weight set, reported in the same verdict because a job needs both.
    #: ``ocr_state`` is "ready" | "missing" | "wrong-revision"; ``ocr_fixable`` means a
    #: fetch would help *and* the network is available to do it.
    with_ocr: bool = False
    ocr_state: str = ""
    ocr_note: str = ""
    ocr_fixable: bool = False

    @property
    def ok(self) -> bool:
        """True only when every variant has bytes a job can actually run on."""

        return bool(self.variants) and all(
            self.states.get(v) == READY for v in self.variants)

    @property
    def job_ready(self) -> bool:
        """Detection ready, and OCR either ready or fetchable by the loader itself.

        The two sets differ in who fetches them: detection is gated, so nothing loads without
        a token and the gate must fetch; the OCR repo is public, and ``transformers`` downloads
        it on first use. So a missing OCR snapshot online is not a blocked job — and offline it
        is exactly that, because there is nobody left to fetch it.
        """

        if not self.ok:
            return False
        if not self.with_ocr:
            return True
        if self.ocr_state == "ready":
            return True
        return bool(self.ocr_fixable and not self.offline)

    def summary(self) -> str:
        """One word, in the order the operator has to deal with the problems."""

        for flag, word in ((self.needs_token, NEEDS_TOKEN), (self.denied, DENIED),
                           (self.needs_network, NEEDS_NETWORK), (self.partial, PARTIAL),
                           (self.failed, FAILED), (self.broken_bundle, BROKEN_BUNDLE)):
            if flag:
                return word
        if any(s == BROKEN_CACHE for s in self.states.values()):
            return BROKEN_CACHE
        return READY if self.ok else MISSING

    def variants_state(self, variant: str) -> str:
        return self.states.get(variant, MISSING)

    def counts(self) -> tuple[int, int]:
        bad = sum(1 for v in self.variants if self.states.get(v) != READY)
        return bad, len(self.variants)

    def human_lines(self) -> list[str]:
        """Lines for a status bar or a log. Short, and each one says what to do."""

        bad, total = self.counts()
        if bad == 0:
            return [f"{total} detection variant(s) ready"]
        lines: list[str] = []
        if self.needs_token:
            lines.append(
                f"{len(self.needs_token)} file(s) need a Hugging Face read token for "
                f"{self.repo_id} and none was found -- https://huggingface.co/settings/tokens "
                f"(a *read* token, and the access request on the model page must be granted)")
        for name in self.denied:
            shown = (self.token if self.token_source == "argument" else "the token") \
                if self.token else "no token"
            lines.append(f"{name}: {self.repo_id} refused {shown} -- not a read token for "
                         f"this repo, or access to it has not been granted")
        for name in self.needs_network:
            lines.append(f"{name}: not on disk, and cannot be fetched while offline")
        for name in self.partial:
            lines.append(f"{name}: only partly downloaded -- what arrived is being kept, "
                         f"and finishing the download is offered")
        for name in self.broken_bundle:
            lines.append(f"{name}: the vendored copy in the model store is not a model (a "
                         f"Git LFS pointer or a stub) -- the backend opens that copy first, "
                         f"so fix the store: python scripts/fetch_models.py")
        for line in self.failed:
            lines.append(line)
        for name in self.next_step:
            lines.append(f"{name}: nothing usable on disk -- fetch it with "
                         f"`python -m animetext_studio --install-weights`"
                         + ("" if self.token else
                            f", which needs a Hugging Face *read* token for {self.repo_id} "
                            f"(https://huggingface.co/settings/tokens, with the access "
                            f"request on the model page granted)"))
        for verdict in self.files:
            if verdict.note and verdict.filename not in self.denied:
                # A refusal already has its own, better sentence above.
                lines.append(f"{verdict.filename}: {verdict.note}")
            elif verdict.state in (hf_cache.STALE, hf_cache.ABSENT, hf_cache.PARTIAL) \
                    and verdict.filename not in (self.needs_token + self.partial
                                                 + self.failed + self.denied
                                                 + self.next_step):
                lines.append(verdict.line())
        if self.cleaned:
            lines.append(f"removed {len(self.cleaned)} cache entr"
                         f"{'y' if len(self.cleaned) == 1 else 'ies'} that claimed weights "
                         f"without holding them")
        return lines

    def as_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary(), "ok": self.ok, "repo": self.repo_id,
            "offline": self.offline, "variants": list(self.variants),
            "states": dict(self.states), "token": bool(self.token),
            "token_source": self.token_source, "attempted": list(self.attempted),
            "cleaned": [str(p) for p in self.cleaned], "failed": list(self.failed),
            "denied": list(self.denied), "partial": list(self.partial),
            "needs_token": list(self.needs_token),
            "needs_network": list(self.needs_network),
            "broken_bundle": list(self.broken_bundle),
            "next_step": list(self.next_step),
            "files": [{"variant": v.variant, "filename": v.filename, "state": v.state,
                       "where": v.where, "action": v.action, "bytes": v.size,
                       "expected_bytes": v.expected, "note": v.note} for v in self.files],
            "lines": self.human_lines(),
        }


def gui_action_for(report: Report) -> tuple[str, str] | None:
    """The one thing the GUI should offer, or ``None`` when there is nothing to offer.

    Two offers exist: finish a download that stopped, and supply a token. A machine that is
    simply offline gets neither -- there is no action to take until it is not.
    """

    if report.partial:
        return ("finish the download", "resume")
    if report.needs_token:
        return ("add a Hugging Face read token", "token")
    if report.denied:
        return ("check the token", "token")
    if getattr(report, "with_ocr", False) and report.ocr_state not in ("", "ready") \
            and report.ocr_fixable:
        return ("fetch the OCR weights", "ocr-fetch")
    return None


def screen_lines(report: Report) -> list[str]:
    """What a launch prints: a headline, then one line per problem."""

    bad, total = report.counts()
    if bad == 0:
        lines = [f"{total} of {total} variants ready"]
    else:
        lines = [f"{bad} of {total} variants cannot run a job"]
        for line in report.human_lines():
            if line not in lines:
                lines.append(line)
    if getattr(report, "with_ocr", False):
        detail = f"ocr: {report.ocr_state}"
        if report.ocr_note:
            detail += f" — {report.ocr_note}"
        lines.append(detail)
    return lines


def verify_token(token: str | None, *, repo_id: str = REPO_ID) -> dict[str, Any]:
    """Ask the hub once whether ``token`` can read ``repo_id``. No download, no cache write.

    Separate from :func:`ensure_weights` on purpose: the gate should not spend a request on
    every launch, but a GUI about to ask for a token wants to know before it offers.
    """

    if not token:
        return {"ok": False, "reason": "no token"}
    try:
        import huggingface_hub

        huggingface_hub.HfApi(token=token).repo_info(repo_id=repo_id, repo_type="model")
    except Exception as exc:  # noqa: BLE001 - classifying anything is the whole point
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"[:300],
                "status": _status_of(exc)}
    return {"ok": True, "reason": "can read the repo"}


# --------------------------------------------------------------------------- the gate


# --------------------------------------------------------------------- P13.3 destination

#: The folder name suggested when the GUI switch is thrown and the field left blank.
LOCAL_DIR_NAME = "models-local"


def project_root() -> Path:
    """The folder holding the ``animetext_studio`` package -- what a bare path means here."""

    return Path(__file__).resolve().parents[2]


def suggested_local_dir() -> Path:
    """``<project root>/models-local``: the folder offered by the GUI switch."""

    return project_root() / LOCAL_DIR_NAME


def resolve_local_dir(value: Path | str | None) -> Path | None:
    """The directory ``paths.weights_local`` means, or ``None`` for the hub cache.

    The config documents a bare name as living under the project root, which is what this does:
    ``Path("models-local")`` alone resolves against whatever directory the process happened to
    be started in, so the same config file would mean a different folder in a terminal from the
    one it means in a double-click. ``~`` is expanded; an absolute path is taken as given.
    """

    text = str(value or "").strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = project_root() / path
    return path


def _bundle_file(store: Any, variant: str, filename: str) -> Path | None:
    """Where a vendored copy of ``filename`` would live inside the model store."""

    getter = getattr(store, "detection_variant_dir", None)
    if getter is None:
        return None
    try:
        return Path(getter(variant)) / Path(filename).name
    except Exception:  # noqa: BLE001 - a store that cannot answer simply has no bundle
        return None


def _local_candidates(local_dir: Path | None, repo_id: str,
                     filename: str) -> list[Path]:
    """Where a local models folder would hold ``filename``, most likely layout first.

    ``hf_hub_download(local_dir=d)`` in the hub version measured here writes ``d/<filename>``
    -- so ``d/yolo12n_animetext/model.onnx``, the flat layout the config documents -- while
    older builds nested it under ``d/<org>--<repo>/``. Both are offered because the folder is
    read by us and written by the library, and the file itself settles the argument. (The
    library also drops a ``.cache/huggingface/`` bookkeeping tree in there; we look past it.)
    """

    if local_dir is None:
        return []
    root = Path(local_dir)
    return [root / filename, root / repo_id.replace("/", "--") / filename]


def _nothing_there(state: hf_cache.FileState) -> bool:
    """A stale claim with no content behind it is absence, not a broken file.

    Worth distinguishing in what we tell the operator: "nothing was ever downloaded" asks for
    a fetch, "something is here and it is not the model" asks for a look at the cache.
    """

    return state.state == hf_cache.STALE and state.size == 0 and state.blob is None


def _attempt(report: Report, variant: str, verdict: FileVerdict, *, token: str | None,
             root: Path | None, local_dir: Path | None, repo_id: str,
             progress: Callable[..., Any] | None) -> str:
    """Ask for the bytes once, then believe only what the disk says afterwards."""

    try:
        _download(repo_id, verdict.filename, token, root, progress, local_dir=local_dir)
    except Exception as exc:  # noqa: BLE001 - every hub error is a verdict here
        code = _status_of(exc)
        if code in (401, 403):
            report.denied.append(verdict.filename)
            verdict.note = f"refused by the hub ({type(exc).__name__} {code})"
            return DENIED
        report.failed.append(f"{verdict.filename}: {type(exc).__name__}: {exc}"[:300])
        verdict.note = f"download failed: {type(exc).__name__} {code or ''}".strip()
        return FAILED

    # Re-read from disk. A returned path is a claim; the file is the fact.
    if local_dir is not None:
        candidates = _local_candidates(local_dir, repo_id, verdict.filename)
        found = next((c for c in candidates if c.is_file()), None)
        floor = hf_cache.MIN_MODEL_BYTES if Path(verdict.filename).name == MODEL_FILE else 0
        verdict.state = (_plain_file_state(found, min_bytes=floor,
                                           expect_bytes=verdict.expected)
                         if found is not None else hf_cache.ABSENT)
        verdict.size = found.stat().st_size if found is not None else 0
        verdict.where = LOCAL if verdict.state == hf_cache.COMPLETE else NOWHERE
    else:
        st = hf_cache.inspect_file(repo_id, verdict.filename, cache_dir=root,
                                   expect_bytes=verdict.expected)
        verdict.state = hf_cache.ABSENT if _nothing_there(st) else st.state
        verdict.size = st.size
        verdict.where = NOWHERE if st.state == hf_cache.ABSENT else CACHE
    return READY if verdict.state == hf_cache.COMPLETE else FAILED


# ------------------------------------------------------------------- P17.2 the OCR set

#: The name OCR verdicts are filed under, so one Report can carry both weight sets.
OCR_SUBJECT = "ocr"


def _ocr_required() -> tuple[str, ...]:
    from .model_store import OCR_REQUIRED_FILES

    return tuple(OCR_REQUIRED_FILES)


def _ocr_pinned() -> str:
    from .model_store import OCR_REVISION

    return str(OCR_REVISION)


def _from_pinned_revision(state: Any, revision: str) -> bool:
    """Did these bytes come from the pinned commit? Another commit is another model."""

    where = str(getattr(state, "link", None) or getattr(state, "blob", None) or "")
    return f"/{revision}/" in where or f"/{revision[:12]}" in where


def check_ocr_weights(store: Any = None, *, cache_dir: Path | str | None = None,
                      offline: bool = False, fetch: bool = False,
                      local_dir: Path | None = None,
                      progress: Callable[..., Any] | None = None
                      ) -> tuple[list[FileVerdict], str, str]:
    """The OCR snapshot, judged the way the detection weights are: the disk, then the pin.

    Returns ``(verdicts, state, note)`` with state one of ``ready``, ``missing`` or
    ``wrong-revision``. The bundle wins because it is the directory the engine opens; the hub
    cache is checked *at* ``OCR_REVISION``, because a snapshot of another commit is not this
    model and calling it ready would be the false assurance the detection check exists to
    remove. Fetching happens only when ``fetch`` says so: the startup check reports, an
    operator gesture installs.
    """

    from .model_store import OCR_REPO

    revision = _ocr_pinned()
    files = _ocr_required()
    verdicts: list[FileVerdict] = []

    try:
        bundled = bool(store is not None and store.has_ocr_snapshot())
    except Exception:                                    # noqa: BLE001 - a check never raises
        bundled = False
    if bundled:
        total = 0
        try:
            total = sum((Path(store.ocr_dir()) / name).stat().st_size for name in files)
        except (OSError, AttributeError):
            pass
        for name in files:
            verdicts.append(FileVerdict(OCR_SUBJECT, name, hf_cache.COMPLETE, where=BUNDLE))
        return verdicts, "ready", f"from the bundle ({total:,} bytes)"

    root = hf_cache.cache_root(cache_dir)

    def look() -> list[tuple[str, Any]]:
        return [(name, hf_cache.inspect_file(OCR_REPO, name, cache_dir=root,
                                             revisions=(revision,))) for name in files]

    states = look()
    missing = [name for name, st in states
               if not (st.usable and _from_pinned_revision(st, revision))]
    if missing and fetch and not offline:
        for name in missing:
            try:
                _download(OCR_REPO, name, None, root, progress, local_dir=local_dir,
                          revision=revision)
            except Exception:                            # noqa: BLE001 - verdicts follow
                pass
        states = look()

    wrong = [name for name, st in states if st.usable and not _from_pinned_revision(st, revision)]
    total = sum(st.size for _, st in states)
    for name, st in states:
        pinned = st.usable and _from_pinned_revision(st, revision)
        verdicts.append(FileVerdict(
            OCR_SUBJECT, name, hf_cache.COMPLETE if pinned else st.state,
            where=CACHE if st.usable else NOWHERE, size=st.size,
            note="" if pinned else (
                f"cached at a different commit; ocr is pinned to {revision[:12]}"
                if st.usable else "")))
    if all(st.usable and _from_pinned_revision(st, revision) for _, st in states):
        return verdicts, "ready", f"from the hub cache at {revision[:12]} ({total:,} bytes)"
    if wrong:
        return verdicts, "wrong-revision", (
            f"the cache holds {', '.join(wrong)} at a different commit; ocr is pinned to "
            f"{revision[:12]} — `--install-weights --ocr` fetches the right one")
    return verdicts, "missing", (
        "not on this machine; the first page downloads it (public repo, no token)"
        if not offline else
        "not on this machine and the network is off — `--install-weights --ocr`")


def ensure_weights(variants: Iterable[str] | None = None, *,
                   store: Any = None,
                   offline: bool | None = None,
                   fetch: bool = False,
                   token: str | None = None,
                   finish_partial: bool = False,
                   local_dir: Path | str | None = None,
                   cache_dir: Path | str | None = None,
                   repo_id: str = REPO_ID,
                   sidecars: bool = False,
                   with_ocr: bool = False,
                   fetch_ocr: bool = False,
                   progress: Callable[..., Any] | None = None) -> Report:
    """Check the weights on disk, clean what is a lie, fetch at most once what is missing.

    ``variants``
        Variant directories inside ``repo_id``; defaults to :data:`DEFAULT_VARIANTS`.
    ``store``
        The model store (anything with ``root`` and ``detection_variant_dir``). Its vendored
        copies win, because that is the file the backend will open: a good one makes the cache
        irrelevant, and a broken one is a fault no cache entry can repair.
    ``offline``
        ``None`` asks the network once. Pass it to say what you already know. Never inferred
        from an empty cache -- that is how a working machine got told its weights were
        unreachable.
    ``fetch``
        May bytes be downloaded? Only for files that need them, only with a token in hand, and
        one attempt each. The diagnosis does not depend on this flag: a check that cannot say
        "a token is what is missing" is not much of a check.
    ``finish_partial``
        Accept the offer for the operator: resume stopped downloads instead of only reporting
        them. Parts are never deleted either way (D113).
    ``local_dir``
        Keep the weights here rather than in the hub cache (the GUI's local-models switch).
        ``None`` means the hub cache; nothing is moved behind anyone's back.

    The reading runs across variants in parallel because it is pure disk I/O; the fetches run
    afterwards, one at a time, so that "exactly one attempt per file" is something the log can
    be read to confirm.
    """

    vs = tuple(dict.fromkeys(tuple(variants) if variants else DEFAULT_VARIANTS))
    token_source = "argument" if token else None
    if token is None:
        token, token_source = hf_token.find_token()
    if offline is None:
        offline = not hf_cache.hub_reachable()

    expected = expected_sizes(vs, store, repo_id=repo_id)
    root = None if local_dir is not None else hf_cache.cache_root(cache_dir)
    local_dir = Path(local_dir) if local_dir is not None else None
    report = Report(variants=vs, repo_id=repo_id, token=token,
                    token_source=token_source, offline=offline)
    partials: dict[str, list[str]] = {v: [] for v in vs}

    def look(variant: str, filename: str) -> FileVerdict:
        """Where the bytes are, in the order the backend itself would find them."""

        base = Path(filename).name
        want = expected.get(filename)
        floor = hf_cache.MIN_MODEL_BYTES if base == MODEL_FILE else 0

        bundle = _bundle_file(store, variant, filename)
        if bundle is not None and bundle.is_file():
            state = _plain_file_state(bundle, min_bytes=floor, expect_bytes=want)
            return FileVerdict(variant, filename, state, where=BUNDLE,
                               size=bundle.stat().st_size, expected=want,
                               note="" if state == hf_cache.COMPLETE else
                               f"the vendored copy at {bundle} is not a model")

        candidates = _local_candidates(local_dir, repo_id, filename)
        if candidates:
            # A local models folder is the whole story: falling back to the hub cache behind
            # someone who asked for their own folder would be rude, and unhelpful.
            found = next((c for c in candidates if c.is_file()), None)
            if found is not None:
                state = _plain_file_state(found, min_bytes=floor, expect_bytes=want)
                return FileVerdict(variant, filename, state, where=LOCAL,
                                   size=found.stat().st_size, expected=want,
                                   note="" if state == hf_cache.COMPLETE else
                                   f"the local copy at {found} is not a model")
            return FileVerdict(variant, filename, hf_cache.ABSENT, where=NOWHERE,
                               expected=want)

        st = hf_cache.inspect_file(repo_id, filename, cache_dir=root, expect_bytes=want)
        if st.state == hf_cache.STALE:
            # The belief goes first, so any retry is a clean one and nothing downstream can
            # find the lie again. Every removal is reported (D112). The verdict keeps
            # describing what was *found*: "there was a 1 MiB stub here" is the information,
            # "absent" after our own sweep would hide it.
            report.cleaned.extend(hf_cache.clean_stale([st], apply=True))
        state = hf_cache.ABSENT if _nothing_there(st) else st.state
        note = ""
        if st.expected and st.size and st.size != st.expected:
            note = f"holds {st.size:,} bytes where {st.expected:,} are expected"
        if st.incomplete:
            partials[variant].append(filename)
            if not note:
                got = sum(s for _, s in st.incomplete)
                note = (f"{got:,} bytes of an unfinished download are being kept beside it "
                        f"to resume from")
        return FileVerdict(variant, filename, state,
                           where=NOWHERE if state == hf_cache.ABSENT else CACHE,
                           size=st.size, expected=st.expected, note=note)

    names = lambda v: [_filename_for(v)] + (                              # noqa: E731
        [_filename_for(v, f) for f in SIDECAR_FILES] if sidecars else [])

    with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, min(4, len(vs)))) as pool:
        per_variant = list(pool.map(lambda v: [look(v, fn) for fn in names(v)], vs))

    for verdicts in per_variant:
        report.files.extend(verdicts)

    for variant, verdicts in zip(vs, per_variant):
        main = verdicts[0]
        name = main.filename

        if main.where == BUNDLE and main.state != hf_cache.COMPLETE:
            # The backend opens the vendored copy whatever else the cache holds, so fetching
            # would change nothing the operator can see. Say where to look instead.
            report.broken_bundle.append(name)
            report.states[variant] = BROKEN_BUNDLE
            continue

        if main.state == hf_cache.COMPLETE and name not in partials[variant]:
            report.states[variant] = READY
            continue

        if main.state in (hf_cache.COMPLETE, hf_cache.PARTIAL):
            # Bytes arrived and stopped, or arrived and something else is still running.
            # Offer; never delete (D113).
            report.partial.append(name)
            if not finish_partial:
                report.states[variant] = PARTIAL
                continue
            main.action = "resumed"
            report.attempted.append(name)
            result = _attempt(report, variant, main, token=token, root=root,
                              local_dir=local_dir, repo_id=repo_id, progress=progress)
            report.states[variant] = READY if result == READY else (
                DENIED if result == DENIED else FAILED)
            continue

        if report.offline:
            report.needs_network.append(name)
            report.states[variant] = NEEDS_NETWORK
            continue
        if not token:
            report.needs_token.append(name)
            report.states[variant] = NEEDS_TOKEN
            continue
        if not fetch:
            # Told, not done -- and "told" has to include what would fix it, or the report
            # ends on a word like "absent" with the next move left as a guess.
            report.next_step.append(name)
            report.states[variant] = BROKEN_CACHE if main.state == hf_cache.STALE else MISSING
            continue

        main.action = "fetched"
        report.attempted.append(name)
        result = _attempt(report, variant, main, token=token, root=root,
                          local_dir=local_dir, repo_id=repo_id, progress=progress)
        if result == DENIED:
            report.states[variant] = DENIED
            continue
        if main.state != hf_cache.COMPLETE:
            report.failed.append(
                f"{name}: the download reported success and the disk disagrees "
                f"({main.state}, {main.size:,} bytes)")
            report.states[variant] = FAILED
            continue
        report.states[variant] = READY

    if with_ocr:
        # P17.2: a job needs both weight sets, so one verdict reports both. The OCR snapshot is
        # reported always and fetched only when the caller asked for it (`--install-weights
        # --ocr`, the panel's offer) — a window opening is not consent to spend a download.
        report.with_ocr = True
        ocr_verdicts, ocr_state, ocr_note = check_ocr_weights(
            store, cache_dir=cache_dir, offline=offline, fetch=fetch_ocr,
            local_dir=local_dir, progress=progress)
        report.files.extend(ocr_verdicts)
        report.ocr_state, report.ocr_note = ocr_state, ocr_note
        report.ocr_fixable = ocr_state != "ready" and not offline

    return report


# --------------------------------------------------------------------------- P13.3 move


@dataclass
class Migration:
    """What :func:`migrate_to_local_dir` did, or would have done."""

    lines: list[str] = field(default_factory=list)
    moved: list[tuple[Path, Path]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)

    @property
    def report(self) -> str:
        return "\n".join(self.lines) if self.lines else "nothing to move"


def migrate_to_local_dir(hf_cache_dir: Path | str | None, local_dir: Path | str,
                         variants: Iterable[str] | None = None, *,
                         repo_id: str = REPO_ID, apply: bool = False,
                         remove_source: bool = False,
                         files: tuple[str, ...] = hf_cache.BUNDLED_FILES) -> Migration:
    """Copy weights out of the hub cache into a plain folder, and say what was touched.

    This is the one place that moves files, and it only runs when the operator asks: a
    switch in the GUI that silently rearranged somebody's cache would be worse than the
    problem it solved. Nothing is deleted unless ``remove_source=True`` says so as well, and
    even then a partial download is left where it is (D112, D113).

    The destination is the flat ``<local_dir>/<variant>/<file>`` layout, which is what
    ``hf_hub_download(local_dir=...)`` writes and what the config documents: a plain
    ``model.onnx`` at full size, with no symlink to go stale behind its own metadata.
    """

    import shutil

    vs = tuple(dict.fromkeys(tuple(variants) if variants else DEFAULT_VARIANTS))
    root = Path(local_dir)
    out = Migration()
    for variant in vs:
        for file in files:
            filename = _filename_for(variant, file)
            state = hf_cache.inspect_file(repo_id, filename, cache_dir=hf_cache_dir)
            if state.state != hf_cache.COMPLETE or state.blob is None:
                out.skipped.append((filename, state.state))
                out.lines.append(f"{filename}: {state.state} in the cache -- left alone")
                continue
            src, dst = state.blob, root / variant / file
            if dst.is_file() and dst.stat().st_size == state.size:
                out.lines.append(f"{filename}: already in {dst.parent}")
                continue
            if apply:
                try:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                except OSError as exc:
                    out.lines.append(f"{filename}: could not write {dst}: {exc}")
                    out.skipped.append((filename, f"write failed: {exc}"))
                    continue
                out.moved.append((src, dst))
                out.lines.append(f"{filename}: {state.size:,} bytes -> {dst}")
                if remove_source:
                    removed = hf_cache.clean_stale([state], apply=True)
                    try:
                        src.unlink(missing_ok=True)
                        removed.append(src)
                    except OSError:
                        pass
                    out.lines.append(f"{filename}: cache entry removed "
                                     f"({len(removed)} path(s), as asked)")
            else:
                out.moved.append((src, dst))
                out.lines.append(f"{filename}: would copy {state.size:,} bytes "
                                 f"{src} -> {dst} (pass apply=True to do it)")
    return out
