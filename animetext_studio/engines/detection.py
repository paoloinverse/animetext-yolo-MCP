"""Detection engine: deepghs/AnimeText_yolo via dghs-imgutils (ONNX Runtime).

Verified upstream API (research/imgutils_yolo.py):
    YOLOModel(repo_id, hf_token=None)
    .model_names -> list[str] | OFFLINE sentinel
    .predict(image, model_name, conf_threshold=None, iou_threshold=0.7,
             allow_dynamic=False) -> [((x0,y0,x1,y1), label, score), ...]
    .clear()

Design notes:
- Heavy imports (imgutils / huggingface_hub / tqdm) are lazy so the app runs
  without the [detect] extra (mock mode, GUI development).
- The repo is GATED: downloads need an HF token whose account accepted the
  terms at https://huggingface.co/deepghs/AnimeText_yolo -> HF_AUTH_REQUIRED
  with actionable steps. Token comes from --hf-token / HF_TOKEN env and is
  never persisted (decision D11).
- score_threshold=None delegates to the repo's per-model threshold.json
  (F1-optimal), exactly like imgutils.
- Backend is ONNX Runtime: CPU by default; installing onnxruntime-gpu makes
  CUDA providers available automatically. Provider selection is delegated to
  imgutils through the ONNX_MODE env var (see `configure_onnx_provider`).
- Thread-safe: one RLock guards load/detect/unload (imgutils additionally
  serializes per-session execution internally).

Verified upstream behaviour this wrapper relies on (imgutils 0.19.0, cross-checked
against research/imgutils_yolo.py and the installed package):
- `model_names` returns the private `_OFFLINE` sentinel (NOT a list) when offline,
  but *propagates* GatedRepoError/401 — hence the broad except in list_models().
- `_open_model` caches sessions per `(pid, thread_ident, model_name)`: warming a
  model on thread A does not reuse the session on thread B (the file is already
  on disk, so a re-open is cheap). Our `_loaded` set is therefore an *engine-level*
  logical flag, not a session handle (decision D14).
- `predict()` reads `model_type.json`/`threshold.json` lazily; pre-fetching them in
  `load()` surfaces auth problems early and makes later runs offline-friendly (D15).
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from ..core import vram
from ..core.config import KNOWN_MODELS
from ..core.model_store import (
    GITHUB_TOKEN_URL, HF_TOKEN_HELP, HF_TOKEN_URL, ModelStore, describe_hf_token,
    discover_hf_token,
)
from ..core.types import BBox, Detection, DETECTION_REPO, ErrorCode, StudioError
from dataclasses import replace

from .base import (
    BaseDetectionEngine, EngineState, EngineStatus, ProgressCallback,
    check_cancel, model_catalog, report,
)

INSTALL_HINT = ("pip install animetext-studio[detect]  "
                "(or: pip install dghs-imgutils onnxruntime huggingface_hub)")
GATED_REPO_URL = "https://huggingface.co/deepghs/AnimeText_yolo"

#: Accepted values for ONNX Runtime provider selection (engine/CLI level, not part
#: of config schema 1.0). "auto" leaves imgutils' own detection in charge:
#: CUDAExecutionProvider when the installed onnxruntime exposes it, else CPU.
PROVIDER_CHOICES: tuple[str, ...] = (
    "auto", "cpu", "cuda", "gpu", "tensorrt", "trt", "coreml", "openvino", "directml",
)


def configure_onnx_provider(provider: Optional[str] = None) -> None:
    """Set/clear ONNX_MODE, which imgutils reads when opening a session.

    imgutils: `open_onnx_model(ckpt, mode=None)` -> `get_onnx_provider(os.environ['ONNX_MODE'])`.
    'auto' clears the variable so that CUDA is picked up automatically when
    onnxruntime-gpu is installed; 'cpu' forces CPU even on a GPU machine.
    """
    if provider is not None and provider not in PROVIDER_CHOICES:
        raise StudioError(
            ErrorCode.INVALID_ARGUMENT,
            f"Unknown ONNX provider {provider!r}.",
            {"choices": list(PROVIDER_CHOICES)},
        )
    if provider in (None, "", "auto"):
        os.environ.pop("ONNX_MODE", None)
    else:
        os.environ["ONNX_MODE"] = provider


#: The device string the app carries (`auto|cpu|cuda[:N]`) to the ONNX Runtime provider
#: name the detector takes. The index is dropped on purpose: ONNX_MODE has no way to name
#: a card, so `cuda:1` asks for "a CUDA device" here and for card 1 in the OCR engine.
#: Anything else (tensorrt, coreml, openvino, directml) passes through untouched.
def provider_for_device(device: str) -> str:
    text = str(device or "auto").strip() or "auto"
    if text == "cpu":
        return "cpu"
    if text == "cuda" or text.startswith("cuda:"):
        return "cuda"
    return text


def configure_offline(offline: bool) -> None:
    """Turn Hugging Face network access off (never on) — decision D26.

    Same import-time trap as :func:`configure_hf_cache_dir`: huggingface_hub resolves
    ``HF_HUB_OFFLINE`` into a module constant at import, so both the env var and the
    constant are set. Only ever *enables* offline mode; a False argument leaves a
    user-supplied ``HF_HUB_OFFLINE=1`` untouched (we must not silently grant network
    access the operator withheld).
    """
    if not offline:
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None:
        constants.HF_HUB_OFFLINE = True


def configure_hf_cache_dir(cache_dir: Optional[str]) -> None:
    """Point huggingface_hub at `cache_dir` — even if it was already imported.

    huggingface_hub resolves HF_HUB_CACHE into a *module-level string constant*
    at import time (hf_hub_download does `cache_dir = constants.HF_HUB_CACHE`), so
    setting the env var alone is silently ignored in a long-running process such as
    the GUI/MCP server. We set the env var (late importers + subprocesses) and patch
    the constant when the module is already loaded (decision D13).
    """
    if not cache_dir:
        return
    path = os.path.abspath(os.path.expanduser(str(cache_dir)))
    os.environ["HF_HUB_CACHE"] = path
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None:
        constants.HF_HUB_CACHE = path
    return path


# ---------------------------------------------------------------------------
# Lazy import seams (monkeypatched in unit tests)
# ---------------------------------------------------------------------------

# imgutils 0.19 parses the class-names dict embedded in a model's metadata with
# `isinstance(node, (ast.Str, ast.Num))`. Both were removed from `ast` in Python 3.12,
# so opening any model that carries names metadata — every AnimeText yolo does — dies at
# session open with `AttributeError: module 'ast' has no attribute 'Str'`. It is not an
# import-time failure, so a version check would be a guess about someone else's code;
# the repair below asks the installed function to parse one trivial dict and, if it
# cannot, swaps in the equivalent that works. Drop it when the pinned imgutils parses
# its own metadata again.
_NAMES_PARSER_REPAIRED: "bool | None" = None


def _names_from_metadata(names_str: Any) -> dict:
    """Read a model's embedded class-names dict, as upstream means to.

    Only literals are evaluated, and anything but string/number keys and values is
    refused — the same guarantee the upstream docstring promises.
    """
    import ast

    try:
        parsed = ast.literal_eval(str(names_str))
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError) as exc:
        raise RuntimeError(f"Invalid names metadata: {names_str!r}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Invalid names metadata: {names_str!r}")
    out: dict = {}
    for key, value in parsed.items():
        if not isinstance(key, (str, int)) or not isinstance(value, (str, int)):
            raise RuntimeError(f"Invalid names entry: {key!r}: {value!r}")
        out[key] = value
    return out


def _yolo_module():
    """The imgutils yolo module, or None.

    Read from `sys.modules` first: `import imgutils.generic.yolo` runs the package's
    eager `__init__`, which pulls in clip/timm/pandas and fails on a minimal install —
    the very case D16 exists for. By the time this is called the engine has imported the
    module it needs, so it is already here.
    """
    mod = sys.modules.get("imgutils.generic.yolo")
    if mod is not None:
        return mod
    try:
        import imgutils.generic.yolo as yolo_mod
        return yolo_mod
    except Exception:
        return None


def _repair_names_parser(yolo_module: Any = None) -> bool:
    """Give the installed imgutils a names parser that runs, if it has not got one.

    The model-open path looks the helper up by name in its own module, so replacing it
    there fixes that path and ours together. The outcome is recorded for the status line
    and the doctor, because a silent monkeypatch is the kind of thing a reader deserves
    to be told about. `yolo_module` is a seam for the tests.
    """
    global _NAMES_PARSER_REPAIRED
    mod = yolo_module if yolo_module is not None else _yolo_module()
    if mod is None:
        # No imgutils on this interpreter (the [detect] extra is optional), so there is
        # nothing to repair — not a fault, and not something to claim either.
        _NAMES_PARSER_REPAIRED = None
        return False
    upstream = getattr(mod, "_safe_eval_names_str", None)
    if upstream is None:  # pragma: no cover - future imgutils may drop the helper
        _NAMES_PARSER_REPAIRED = False
        return False
    try:
        upstream("{0: 'a'}")
        repaired = False
    except AttributeError:
        mod._safe_eval_names_str = _names_from_metadata
        repaired = True
    except Exception:  # a different fault is not ours to paper over
        repaired = False
    _NAMES_PARSER_REPAIRED = repaired
    return repaired


def names_parser_repaired() -> "bool | None":
    """Whether the installed imgutils needed this repair (None: not yet determined)."""
    return _NAMES_PARSER_REPAIRED


def _import_yolo_model():
    """Import YOLOModel lazily; tolerate broken optional siblings of the subpackage.

    `imgutils.generic.__init__` eagerly imports every submodule (clip, yoloseg,
    timm/opencv-backed helpers). On a minimal `[detect]` install those can fail even
    though the YOLO path itself is perfectly usable, so we fall back to the direct
    module import (decision D16).
    """
    try:
        from imgutils.generic import YOLOModel
        _repair_names_parser()
        return YOLOModel
    except ImportError as exc_pkg:
        try:
            from imgutils.generic.yolo import YOLOModel
            _repair_names_parser()
            return YOLOModel
        except ImportError:
            raise StudioError(
                ErrorCode.ENGINE_LOAD_FAILED,
                "Detection backend not installed (dghs-imgutils).",
                {"hint": INSTALL_HINT, "reason": str(exc_pkg)},
            ) from exc_pkg


# ---------------------------------------------------------------------------
# On-premises (bundled) weights — decision D26
#
# imgutils always resolves `<variant>/model.onnx` through hf_hub_download, so the only
# clean way to feed it files from disk is a thin subclass that resolves locally first
# and delegates to the Hub otherwise. The class is built at call time because the base
# itself is lazily imported (the app must import without the [detect] extra).
# ---------------------------------------------------------------------------

_BUNDLED_CLS_CACHE: dict[tuple, type] = {}

#: Hard ceiling on the Hugging Face model listing (decision D27). imgutils resolves it
#: with an fsspec glob that has no timeout of its own, and a stalled or 401-looping
#: connection therefore blocks forever — unacceptable in a GUI or an MCP server, where
#: the listing sits on the first `detect()` call. Past this we answer from the bundle
#: plus the documented presets and say so in `status().detail`.
LISTING_TIMEOUT_SECONDS = 10.0

#: Fallback for bases that do not carry imgutils' private `_global_lock` (test
#: stand-ins, alternative backends). One process-wide RLock is enough there.
_FALLBACK_LOCK = threading.RLock()


def _listing_lock():
    """The base class' listing lock when it has one, else a process-wide lock."""
    return _FALLBACK_LOCK


#: The first bytes of a Git LFS pointer — what lands on disk when the weights themselves were
#: never fetched, and the reason onnxruntime then reports a protobuf or file error.
_LFS_POINTER_PREFIX = b"version https://git-lfs"

#: Anything smaller than this is not a YOLO model. The smallest published variant is ~10 MB, so a
#: 1 MB floor cannot reject a real file and catches every pointer, stub and aborted download.
_MIN_WEIGHTS_BYTES = 1 << 20


def _weights_look_wrong(path) -> Optional[str]:
    """Why `path` is not a model file, or None if it looks like one.

    Says the reason rather than letting onnxruntime guess. An operator's Hub cache held 44 KB where
    80 MB belonged and the only thing the app would say was "Detection backend failure at open
    session" — imgutils logs "Model … loaded with provider" one line *before* it builds the
    session, so a terminal full of "loaded" had in fact loaded nothing, seven times.
    """
    try:
        size = path.stat().st_size
    except OSError:
        return (f"no file is there at all: {path}")
    if size < _MIN_WEIGHTS_BYTES:
        what = "a Git LFS pointer, not the weights"
        try:
            with path.open("rb") as handle:
                if not handle.read(len(_LFS_POINTER_PREFIX)).startswith(_LFS_POINTER_PREFIX):
                    what = ("a stub or an interrupted download" if size else "an empty file")
        except OSError:
            pass
        return (f"it is {size:,} bytes — {what}. The real file is tens of megabytes: {path}")
    return None


def _weights_diagnosis(repo_id: str, model_name: str,
                       missing_is_a_problem: bool = True) -> Optional[StudioError]:
    """A precise complaint about the cached weights, if there is something to complain about.

    `missing_is_a_problem` is the difference between an accusation and an observation. Asked before
    a download, an absent file is the normal case — nothing is cached yet, so the download should
    simply run, and calling that an error would break every first run. Asked after an attempt
    failed, the same absence is the finding: it is what a 44 KB cache looks like from the inside.
    """
    # Asked the filesystem, not huggingface_hub. `try_to_load_from_cache` answers from metadata
    # written before the bytes arrive, and that metadata outlives a 401 or an interrupted transfer
    # - which is how a cache of 44 KB came to be reported as a loaded model. (D111)
    from ..core import hf_cache
    try:
        state = hf_cache.inspect_file(repo_id, f"{model_name}/model.onnx")
    except OSError:                                    # a diagnostic never becomes the problem
        return None
    if state.usable:
        return None
    if state.state == hf_cache.ABSENT and not missing_is_a_problem:
        return None                              # nothing cached yet: let the download run
    wording = ("is only partly downloaded" if state.state == hf_cache.PARTIAL
               else "were never really downloaded" if state.state == hf_cache.ABSENT
               else "look downloaded and are not")
    return StudioError(
        ErrorCode.DOWNLOAD_FAILED,
        f"The weights for {model_name} {wording} — {state.describe()}.",
        {"hint": (f"Re-fetch them:  python scripts/fetch_models.py --variants {model_name}"
                  "  (add --force to replace what is there now). If that still leaves a small "
                  "file, delete this directory and run it again:  ~/.cache/huggingface/hub/"
                  f"models--{repo_id.replace('/', '--')}")},
    )


#: Guards the first open of each model against threads that start at the same moment. Re-entrant,
#: because the code inside it calls into imgutils, which takes its own loader lock.
_FIRST_OPEN_LOCK = threading.RLock()


def _session_key(model_name: str) -> tuple:
    """Cache key for an opened ONNX session: process and model, never the thread (D109).

    imgutils' own key is ``(pid, thread_ident, model)``, which is a session per click in an app
    that starts a thread per job. The thread is what comes out; the process stays, because a
    session belongs to the address space holding its weights, not to whichever thread asked
    first. Coexisting with the parent's 3-tuples in the same dict is deliberate — they are
    different keys, and the parent's are written at most once per model.
    """
    return (os.getpid(), str(model_name))


def _bundled_yolo_class() -> type:
    """Build (once per base class) a YOLOModel subclass that prefers local files."""
    base = _import_yolo_model()
    key = (base.__module__, base.__name__, id(base))
    cached = _BUNDLED_CLS_CACHE.get(key)
    if cached is not None:
        return cached[0]

    import ast
    import json
    from pathlib import Path

    try:  # private helper; ast.literal_eval is a faithful fallback for `{0: 'x'}` metadata
        from imgutils.generic.yolo import _safe_eval_names_str as _eval_names
    except Exception:  # pragma: no cover - depends on imgutils internals
        def _eval_names(text):  # noqa: D103
            return ast.literal_eval(str(text))
    try:
        from imgutils.generic.yolo import _model_load_lock  # reuse upstream locking
    except Exception:  # pragma: no cover
        _guard = threading.RLock()

        class _NullLock:
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def _model_load_lock(): return _guard   # type: ignore[misc]

    class BundledYOLOModel(base):     # type: ignore[misc, valid-type]
        """YOLOModel with an on-premises directory in front of the Hugging Face Hub.

        ``local_root`` holds `<variant>/model.onnx` (+ optional threshold.json /
        model_type.json / labels.json). Anything missing falls back to the upstream
        Hub path, so this is a strict superset of the parent's behaviour.
        """

        def _init_bundled(self, store, listing_timeout: float = LISTING_TIMEOUT_SECONDS) -> None:
            """Attach the on-premises bundle: a :class:`ModelStore`, a path, or None.

            Delegating the listing to ModelStore is the point: "is this variant usable
            on disk" is then answered identically by the engine, the catalog's
            ``source`` label and ``--model-status`` (a 1 kB half-copied ONNX must not
            count as bundled anywhere). A bare directory is accepted for callers that
            have no store (tests, ad-hoc scripts).
            """
            self.bundled = store if isinstance(store, ModelStore) else None
            self.bundled_root = None if self.bundled is not None else (
                Path(store) if store is not None else None)
            self.listing_timeout = float(listing_timeout)
            self.listing_state = "unset"     # ok | timeout | offline | error:<Type> | unset
            # (model, filename) -> path, for weights that replaced a bundled file *this session*
            # after the bundled one was found corrupt (P9.1). In-memory only: nothing on disk is
            # moved, renamed or deleted, because a corrupt file is the user's to decide about.
            self.override_files: dict[tuple[str, str], Path] = {}

        # -- resolution ----------------------------------------------------

        def _root_dir(self):
            if self.bundled is not None:
                return self.bundled.detection_root
            return getattr(self, "bundled_root", None)

        def local_file(self, model_name: str, filename: str):
            override = getattr(self, "override_files", {}).get((str(model_name), filename))
            if override is not None:
                return override
            root = self._root_dir()
            if root is None:
                return None
            path = root / str(model_name) / filename
            try:
                return path if (path.is_file() and path.stat().st_size > 0) else None
            except OSError:
                return None

        def local_names(self) -> list[str]:
            if self.bundled is not None:
                return self.bundled.bundled_detection_variants()
            root = self._root_dir()
            if root is None or not root.is_dir():
                return []
            out = []
            for child in sorted(root.iterdir()):
                try:
                    if child.is_dir() and (child / "model.onnx").stat().st_size > 0:
                        out.append(child.name)
                except OSError:
                    continue
            return out

        # -- overrides -----------------------------------------------------

        @property
        def model_names(self):
            """Bundled variants first, plus the repo's list — without ever wedging.

            Three guarantees, in order:

            1. **Offline never asks.** With ``paths.offline`` the answer is the bundle
               plus the documented presets, and no socket is opened. (imgutils' own
               listing ignores ``HF_HUB_OFFLINE`` — it builds an fsspec filesystem and
               globs it, which blocks on a live HTTPS call.)
            2. **Online is bounded.** The repo glob runs in a daemon thread with
               :data:`LISTING_TIMEOUT_SECONDS`; a stalled or 401-looping connection
               degrades to bundle + presets instead of freezing the GUI/MCP.
            3. **A failure never hides local weights.** Anything the repo cannot answer
               for, the bundle answers; with nothing bundled the parent's exception (or
               its OFFLINE sentinel) propagates unchanged, so the engine's own fallback
               and ``status().detail`` behave exactly as before.

            The parent's private fields are read defensively: the real ``imgutils``
            YOLOModel always has them, but a lightweight stand-in (unit tests, a future
            backend) must not turn a listing into an AttributeError.
            """
            cached = getattr(self, "_model_names", None)
            if cached is not None:
                return cached
            local = self.local_names()
            fallback = list(dict.fromkeys(local + list(KNOWN_MODELS)))

            if self.bundled is not None and self.bundled.offline:
                self.listing_state = "offline"
                self._model_names = fallback      # also seeds the parent's cache
                return fallback

            box: dict[str, Any] = {}

            def _ask_repo():
                try:
                    box["names"] = super(BundledYOLOModel, self).model_names  # type: ignore[misc]
                except BaseException as exc:      # noqa: BLE001 - reported to the caller
                    box["error"] = exc

            worker = threading.Thread(target=_ask_repo, name="hf-model-listing", daemon=True)
            worker.start()
            worker.join(self.listing_timeout)
            if worker.is_alive():
                # Deliberately not cached: a later call may reach the repo after all.
                self.listing_state = "timeout"
                return fallback
            if "error" in box:
                self.listing_state = f"error:{type(box['error']).__name__}"
                if local:
                    return fallback
                raise box["error"]
            remote = box["names"]
            self.listing_state = "ok"
            if not isinstance(remote, (list, tuple)):   # the OFFLINE sentinel
                return fallback if local else remote
            merged = list(local) + [n for n in remote if n not in local]
            self._model_names = merged
            return list(merged)

        def _open_model(self, model_name: str):
            """One session per process per model — never one per thread (decision D109).

            imgutils keys its own session cache by ``(pid, thread_ident, model)``. In a script
            that is harmless; in this app it is a leak with a growth curve. `JobManager` starts a
            thread per job, so every click of Generate opened another copy of the weights, and
            the entries for the threads that had already finished were never released. Measured
            on this machine: six overlapping job threads held seven live InferenceSessions, and
            all seven were still held after the threads died — around 560 MB of yolo12m at once,
            until a load failed and said only "Detection backend failure at open session".

            Keyed by process and model, the second thread onward reuses the first session.
            Safe, not merely cheaper: ONNX Runtime sessions are documented as shareable, and
            imgutils serialises execution with the per-entry ``exec_lock`` it gets from this
            tuple — one session now means one lock in front of it, which is exactly what that
            lock is for.

            The parent still resolves and opens a file that is not bundled, and still writes its
            own thread-keyed entry — once, ever, because this key answers before the parent is
            asked again.
            """
            shared = self.__dict__.setdefault("_models", {})
            key = _session_key(model_name)
            if key in shared:
                return shared[key]
            path = self.local_file(model_name, "model.onnx")
            if path is None:
                # An RLock of our own, not the loader lock: the parent takes that one inside
                # `super()._open_model`, so holding it here would deadlock. Its re-entrancy is what
                # makes this safe to wrap. Without it, six threads cold-starting together all miss
                # the cache and each open a session; with it, one opens and five wait and share.
                with _FIRST_OPEN_LOCK:
                    if key in shared:                           # second look, after the wait
                        return shared[key]
                    _ask_before_download(self, model_name, "model.onnx")
                    # What the cache already holds gets inspected before onnxruntime is asked to
                    # read it: a pointer or a stub would otherwise fail inside ORT, and the reason
                    # would come out as a backend error. A miss returns None and the download runs.
                    complaint = _weights_diagnosis(self.repo_id, model_name,
                                                   missing_is_a_problem=False)
                    if complaint is not None:
                        raise complaint
                    try:
                        entry = super()._open_model(model_name)  # noqa: super-with-arguments
                    except Exception as exc:
                        # If the download came back wrong, say that instead of what ORT thought.
                        raise _weights_diagnosis(self.repo_id, model_name) or _classify(
                            exc, f"open session {model_name}") from exc
                    shared.setdefault(key, entry)
                return shared[key]
            wrong = _weights_look_wrong(Path(path))
            if wrong is not None:                     # a bundled file can be truncated as easily
                raise StudioError(
                    ErrorCode.DOWNLOAD_FAILED,
                    f"The bundled weights for {model_name} are not a model — {wrong}.",
                    {"hint": f"Re-fetch into the bundle:  python scripts/fetch_models.py "
                             f"--variants {model_name} --force"},
                )
            try:      # lazy: only opening bundled weights needs onnxruntime plumbing
                from imgutils.utils import open_onnx_model
            except ImportError as exc:
                raise StudioError(
                    ErrorCode.ENGINE_LOAD_FAILED,
                    "Cannot open the bundled ONNX model (dghs-imgutils missing).",
                    {"hint": INSTALL_HINT, "reason": str(exc)},
                ) from exc
            cache_key = _session_key(model_name)
            self.__dict__.setdefault("_models", {})
            with _model_load_lock():
                if cache_key not in self._models:
                    model = open_onnx_model(str(path))
                    metadata = model.get_modelmeta()
                    if "imgsz" in metadata.custom_metadata_map:
                        size = tuple(json.loads(metadata.custom_metadata_map["imgsz"]))
                        max_infer_size = size if len(size) == 2 else 640
                    else:
                        max_infer_size = 640
                    names_map = _eval_names(metadata.custom_metadata_map["names"])
                    labels = [names_map[i] for i in range(len(names_map))]
                    self._models[cache_key] = (model, max_infer_size, labels, threading.Lock())
            return self._models[cache_key]

        # NOTE: `_get_model_type` and `_get_default_thresholds` below cache by model name only,
        # in dicts of their own; they were never thread-keyed and read small JSON files.

        def _get_model_type(self, model_name: str):
            path = self.local_file(model_name, "model_type.json")
            if path is None:
                _ask_before_download(self, model_name, "model_type.json")
                return super()._get_model_type(model_name)       # noqa: super-with-arguments
            cache = self.__dict__.setdefault("_model_types", {})
            with getattr(self, "_model_meta_lock", _FALLBACK_LOCK):
                if model_name not in cache:
                    try:
                        cache[model_name] = json.loads(path.read_text(encoding="utf-8"))["model_type"]
                    except Exception:
                        cache[model_name] = "yolo"
            return cache[model_name]

        def _get_default_thresholds(self, model_name: str):
            path = self.local_file(model_name, "threshold.json")
            if path is None:
                _ask_before_download(self, model_name, "threshold.json")
                return super()._get_default_thresholds(model_name)  # noqa: super-with-arguments
            cache = self.__dict__.setdefault("_model_thresholds", {})
            with getattr(self, "_model_meta_lock", _FALLBACK_LOCK):
                if model_name not in cache:
                    try:
                        cache[model_name] = json.loads(path.read_text(encoding="utf-8"))["threshold"]
                    except Exception:
                        cache[model_name] = None
            return cache[model_name]

    # The base is stored alongside the subclass: it keeps the object alive, so the
    # `id()` in the key can never be recycled for a different class (which would hand
    # a later caller a subclass of a stale, garbage-collected base).
    _BUNDLED_CLS_CACHE[key] = (BundledYOLOModel, base)
    return BundledYOLOModel


def _hf_download(repo_id: str, filename: str, token: Optional[str] = None, tqdm_class=None) -> str:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise StudioError(
            ErrorCode.ENGINE_LOAD_FAILED,
            "huggingface_hub not installed.",
            {"hint": INSTALL_HINT, "reason": str(exc)},
        ) from exc
    # The disk is asked first, and in our own words rather than the hub's.
    #
    # Two separate ways to have the bytes and still be refused, both reported from real runs:
    #
    # 1. `hf_hub_download` resolves the revision before it looks at the cache, and on a GATED
    #    repo that resolution is a credentialed request. With no token it returns 401 whether
    #    or not the file is on disk, so "cached, needs nothing" and "absent, needs a token"
    #    arrive as one error telling you to fetch a credential you do not need.
    #
    # 2. Even `local_files_only=True` answers from *bookkeeping*, not from bytes: it wants the
    #    cache's revision ref and per-file metadata. A cache written by imgutils' own downloader
    #    — which lists the repo tree rather than calling `hf_hub_download`, exactly as in the
    #    trace of the run this fixes — has the snapshot symlinks and the 80 MB of content and
    #    none of that paperwork. So the file is there, the offline call reports a miss, the next
    #    call goes to the network, and the gated repo answers 401. `--doctor` and the fetch gate
    #    have described this cache correctly for weeks (`core/hf_cache.py` exists because of it);
    #    this is the download seam finally agreeing with them.
    from ..core import hf_cache                        # lazy, like every heavy import here
    try:
        state = hf_cache.inspect_file(repo_id, filename)   # walks the tree; opens no socket
    except OSError:                                      # a strange tree is the hub's problem to solve
        state = None
    if state is not None and state.usable:
        # The snapshot entry keeps the real name (`model.onnx`), which some loaders read; the
        # blob behind it is the content, shared-blob layouts included.
        for candidate in (state.link, state.blob):
            if candidate is not None and os.path.isfile(candidate):
                return str(candidate)

    if not token:
        try:
            return hf_hub_download(
                repo_id=repo_id, repo_type="model", filename=filename,
                local_files_only=True,
            )
        except Exception:  # noqa: BLE001 - a cache miss is expected; the call below reports
            pass

    return hf_hub_download(
        repo_id=repo_id, repo_type="model", filename=filename,
        token=token, tqdm_class=tqdm_class,
    )


# ---------------------------------------------------------------------------
# What the right credential is — said out loud, in every refusal (decision D106)
# ---------------------------------------------------------------------------

def _auth_steps(context: str) -> list:
    """The three things to do about a refusal, in order, naming the token by its shape.

    "Authentication failed" is not an actionable sentence to someone who has just pasted a
    token they were sure was right. The shape (``hf_``) and the site it comes from are the two
    facts that turn "it does not work" into "I was on github.com, I need to be on huggingface.co".
    """
    return [
        f"1. Log in and accept the access terms at {GATED_REPO_URL}",
        f"2. Create a Read token at {HF_TOKEN_URL} — a Hugging Face token, which starts with "
        "\"hf_\". A GitHub token (\"github_pat_…\", \"ghp_…\", from "
        f"{GITHUB_TOKEN_URL}) is another site's credential and is always refused here",
        "3. Provide it: the panel's \"HF token\" field, $HF_TOKEN, a token file, or --hf-token",
        f"(refused at: {context})",
    ]


# ---------------------------------------------------------------------------
# One request, before the library makes eight (decision D107)
#
# A file that is not in the bundle is resolved by imgutils' own HTTP client, with its own
# retries, outside our try/except. So a refusal arrives as a burst of HEAD requests over most
# of a minute and no message at all — which is exactly what the operator watched on 2026-11-29
# while huggingface.co refused a GitHub token eight times. One HEAD, asked by us, answers the
# same question in one round trip and can be turned into a sentence.
# ---------------------------------------------------------------------------

#: One HEAD, no retries. Long enough for a slow link, short enough not to be the thing that
#: made the GUI feel stuck.
PREFLIGHT_TIMEOUT_SECONDS = 10.0

#: (repo_id, token fingerprint) -> ("ok",) | ("refuse", message, reason). The key holds a hash
#: of the token, never the token; the verdict is in memory and dies with the process.
_preflight: dict = {}
_preflight_lock = threading.Lock()


def _token_fingerprint(token: Optional[str]) -> str:
    import hashlib                                  # lazy, as everywhere in this module
    return hashlib.sha256((token or "").encode("utf-8")).hexdigest()[:16]


def _ask_before_download(backend, model_name: str, filename: str) -> None:
    """Pre-flight on the imgutils path, which is the one nobody is watching.

    Offline never asks, and a file the bundle can answer for never needed asking. The token
    tested is the one the backend will actually send — which is why a token typed after the
    backend was built has to reach it (D108), or the pre-flight would test a token that is not
    in use and bless a download that then fails.
    """
    store = getattr(backend, "bundled", None)
    if store is not None and getattr(store, "offline", False):
        return
    repo = getattr(backend, "repo_id", None) or DETECTION_REPO
    _preflight_hub(repo, f"{model_name}/{filename}", getattr(backend, "_hf_token", None))


def _preflight_hub(repo_id: str, filename: str, token: Optional[str]) -> None:
    """Ask the Hub once whether *token* may read *filename*. Raise on a refusal, else return.

    Deliberately timid about everything that is not an auth refusal: a timeout, a proxy, a 500,
    a 404 or an absent ``huggingface_hub`` all return quietly and leave the real download to try
    — the pre-flight must never itself be the reason something failed. Only 401 and 403, the
    answers that will not change if asked again, are cached and raised.
    """
    key = (str(repo_id), _token_fingerprint(token))
    with _preflight_lock:
        verdict = _preflight.get(key)
    if verdict is not None:
        if verdict[0] == "ok":
            return
        raise StudioError(ErrorCode.HF_AUTH_REQUIRED, verdict[1],
                          {"steps": _auth_steps(f"{repo_id}/{filename}"), "reason": verdict[2]})

    message = reason = ""
    allowed = True
    try:
        from huggingface_hub import get_session, hf_hub_url
        from huggingface_hub.utils import build_hf_headers
    except ImportError:                              # no hub client: nothing to ask
        return
    try:
        response = get_session().head(
            hf_hub_url(repo_id=repo_id, filename=filename, repo_type="model"),
            headers=build_hf_headers(token=token), follow_redirects=True,
            timeout=PREFLIGHT_TIMEOUT_SECONDS)
        status = int(response.status_code)
    except Exception as exc:                         # network, proxy, timeout: not our call
        return

    if status in (401, 403):
        allowed = False
        shape = describe_hf_token(token)
        # Three different sentences for three different situations, because "authentication
        # failed" covers all three and helps with none. Saying "this token was refused" when no
        # token was sent is the kind of detail that costs someone another hour.
        head = (f"No token was in use, so {repo_id} answered HTTP {status} for the file. "
                if not token else
                f"Hugging Face refused this token for {repo_id} (HTTP {status}). ")
        named = shape["message"] + " " if shape["kind"] in ("github", "unknown") else ""
        message = (head + "The repo is gated: its file list is public, its weights are not. "
                   + named + HF_TOKEN_HELP.format(gated_repo_url=GATED_REPO_URL))
        reason = f"HEAD {status}"
    with _preflight_lock:
        _preflight[key] = ("ok",) if allowed else ("refuse", message, reason)
    if not allowed:
        raise StudioError(ErrorCode.HF_AUTH_REQUIRED, message,
                          {"steps": _auth_steps(f"{repo_id}/{filename}"), "reason": reason})


# ---------------------------------------------------------------------------
# Error classification (by type name / HTTP status: no hard hub dependency)
# ---------------------------------------------------------------------------

_AUTH_NAMES = {"GatedRepoError"}
_NOT_FOUND_NAMES = {"EntryNotFoundError", "RepositoryNotFoundError", "RevisionNotFoundError"}
_NETWORK_NAMES = {"LocalEntryNotFoundError", "OfflineModeIsEnabled", "ConnectionError",
                  "ConnectTimeout", "ReadTimeout", "Timeout", "ProxyError", "SSLError",
                  "ChunkedEncodingError"}


def _classify(exc: Exception, context: str) -> StudioError:
    if isinstance(exc, StudioError):
        return exc
    name = type(exc).__name__
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if name in _AUTH_NAMES or status in (401, 403):
        return StudioError(
            ErrorCode.HF_AUTH_REQUIRED,
            f"Hugging Face denied access to {context}. The detection model repo is gated — its "
            "file list is public, its weights are not. "
            + HF_TOKEN_HELP.format(gated_repo_url=GATED_REPO_URL),
            {
                "steps": _auth_steps(context),
                "reason": str(exc),
            },
        )
    if name in _NOT_FOUND_NAMES or status == 404:
        return StudioError(ErrorCode.MODEL_NOT_FOUND, f"Not found on Hugging Face: {context}.",
                           {"reason": str(exc)})
    if name in _NETWORK_NAMES or isinstance(exc, (ConnectionError, TimeoutError)):
        return StudioError(ErrorCode.DOWNLOAD_FAILED, f"Download/network failure for {context}.",
                           {"reason": str(exc)})
    if isinstance(exc, ImportError):
        # imgutils itself lazily imports onnxruntime/gradio; always say how to fix it.
        return StudioError(ErrorCode.ENGINE_LOAD_FAILED,
                           f"Detection backend is incomplete at {context}.",
                           {"hint": INSTALL_HINT, "reason": f"{name}: {exc}"})
    # The reason goes in the message, not only in `details`. The GUI's status line and the CLI's
    # one-line error show the message, and an operator who is told "backend failure at open
    # session" with a real ONNX Runtime sentence buried in a field they never saw has to come back
    # and ask what happened — which is exactly what happened on 2026-11-29.
    reason = f"{name}: {exc}"
    return StudioError(
        ErrorCode.ENGINE_LOAD_FAILED,
        f"Detection backend failure at {context} — {reason[:300]}",
        {"reason": reason},
    )


def _progress_tqdm(progress: ProgressCallback):
    """tqdm subclass reporting integer-percent download progress (throttled)."""
    try:
        from tqdm import tqdm
    except ImportError:
        return None

    class _ProgressTqdm(tqdm):
        def update(self, n=1):
            super().update(n)
            total = getattr(self, "total", None)
            if total:
                percent = int(min(99.0, 100.0 * self.n / total))
                if percent != getattr(self, "_last_percent", -1):
                    self._last_percent = percent
                    report(progress, "download", percent, f"{self.n}/{total} bytes")

    return _ProgressTqdm


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class DetectionEngine(BaseDetectionEngine):
    def __init__(
        self,
        repo_id: str = DETECTION_REPO,
        hf_token: Optional[str] = None,
        hf_cache_dir: Optional[str] = None,
        provider: Optional[str] = None,
        models_dir: Optional[str] = None,
        offline: bool = False,
        listing_timeout: float = LISTING_TIMEOUT_SECONDS,
        min_free_vram_mb: int = 1024,
    ) -> None:
        super().__init__(backend="onnxruntime", device=provider or "auto")
        self._provider = provider or "auto"
        self._min_free_vram_mb = max(0, int(min_free_vram_mb))
        self._decision: Optional[Any] = None
        self._repo_id = repo_id
        self._hf_token = hf_token
        self._store = ModelStore(models_dir, offline=offline)
        self._listing_timeout = float(listing_timeout)
        self._yolo: Any = None
        self._names: Optional[list[str]] = None      # cached repo model list
        self._names_offline = False                  # True -> fallback list in use
        # model_name -> the Hub path that replaced a corrupt bundled file this session (P9.1).
        # In-memory only, and reported in `status().detail`; nothing on disk is touched.
        self.recovered_via_hub: dict[str, str] = {}
        configure_onnx_provider(provider)
        configure_hf_cache_dir(hf_cache_dir)
        configure_offline(offline)

    @property
    def model_store(self) -> ModelStore:
        """The on-premises bundle this engine resolves weights from (D26)."""
        return self._store

    @property
    def requested_provider(self) -> str:
        """The ONNX Runtime provider this engine was asked to use (`auto` = decide here)."""
        return self._provider

    @property
    def device_decision(self) -> Optional[Any]:
        """The last room-on-the-device measurement, or None while nothing has been measured."""
        return self._decision

    def set_device(self, device: str) -> Optional[str]:
        """Take the app's device choice (`auto|cpu|cuda[:N]`) as this engine's provider (P14).

        The GUI's Device field and `--device` are one request about where inference happens, so
        they reach the detector as well: `cpu` means the CUDA execution provider is not used at
        all, which is the difference between a GPU being free and a GPU being free. ONNX_MODE
        cannot name a card, so `cuda:1` asks the detector for *a* CUDA device and the OCR engine
        for card 1 — the same split `--warm-devices` already made.
        """
        return self.set_provider(provider_for_device(device))

    def set_provider(self, provider: Optional[str]) -> Optional[str]:
        """Retarget the ONNX Runtime provider. Returns the sentence when it changed.

        The provider is process state read when a session is *opened*, so a change only reaches
        sessions opened afterwards: an open session is closed rather than quietly left running
        where it was. That costs the next page a session open, and it is precisely what asking
        for another device means.
        """
        wanted = str(provider or "auto").strip() or "auto"
        configure_onnx_provider(wanted)                 # validates; raises on a name it lacks
        with self._lock:
            if wanted == self._provider:
                return None                             # the common case: nothing moved
            previous, held = self._provider, sorted(self._loaded)
            self._provider = wanted
            self._device = wanted
            self._decision = None
            if held:
                self._unload_locked()
                return (f"detection provider: {previous} -> {wanted}; closed {len(held)} "
                        f"session(s) opened on {previous} so the change takes effect")
            return f"detection provider: {previous} -> {wanted}"

    def _measure_room(self, weights_path: Any) -> Optional[Any]:
        """Is there room on the CUDA device the ONNX provider would take? None if unmeasured.

        Only consulted when the provider would actually reach for the GPU (`auto` on a box with
        a CUDA EP, or an explicit `cuda`), and never one that imports torch: the detector runs
        without it. A CUDA EP grabs an arena of its own, which is why an `auto` that cannot pay
        is sent to the CPU here too — the same decision the OCR engine makes, from the same
        measurement, so the two halves cannot disagree about what the card looked like.
        """
        mode = (os.environ.get("ONNX_MODE") or "auto").strip().lower()
        if mode in ("", "cpu"):
            return None                                  # nothing will touch the device
        explicit = mode not in ("auto",)
        decision = vram.measure("cuda", weights_path=weights_path, dtype="auto",
                                margin_bytes=self._min_free_vram_mb * vram.MIB)
        self._decision = decision
        if decision.measured and not decision.use_cuda:
            if explicit:
                return decision                          # asked for CUDA by name: warn, proceed
            configure_onnx_provider("cpu")               # the self-chosen path may be overruled
            self._provider = "cpu"
            self._device = "cpu"
            return decision
        return decision if decision.measured else None

    def set_hf_token(self, token: Optional[str]) -> bool:
        """Take a token typed into the panel, and drop the variant list it could not fetch.

        The listing is the first thing a token changes: without one the gated repo answers 401 and
        the engine falls back to the compiled presets (`models: presets`). Keeping that stale list
        after the user has just supplied the thing that was missing would be the worse kindness,
        so the cache is cleared and the next listing — a user action, never a startup one (D27) —
        goes out with the token on it.
        """
        kept = super().set_hf_token(token)
        with self._lock:
            self._names = None
            self._names_offline = False
            # D108: the backend keeps its own copy of the token, and the panel's listing has
            # usually built it before anyone typed anything. Updating only our field would leave
            # a correct token in the engine and an empty one in the object that reads the Hub —
            # a token that is set, reported as set, and not used.
            if self._yolo is not None:
                try:
                    self._yolo._hf_token = self._token()
                except Exception:                            # a stand-in backend without the field
                    pass
        return kept

    #: ONNX Runtime provider name -> short device label used by the GUI/MCP status.
    PROVIDER_DEVICES: dict[str, str] = {
        "CPUExecutionProvider": "cpu",
        "CUDAExecutionProvider": "cuda",
        "TensorrtExecutionProvider": "tensorrt",
        "CoreMLExecutionProvider": "coreml",
        "OpenVINOExecutionProvider": "openvino",
        "DmlExecutionProvider": "directml",
        "AzureExecutionProvider": "azure",
    }

    # -- internals ----------------------------------------------------------

    def _token(self) -> Optional[str]:
        """Explicit token, then ``HF_TOKEN``, then a local token file (see D26/model_store).

        The value is only ever handed to the Hub client: it never reaches `status()`, a
        log line or an exported config.
        """
        return discover_hf_token(self._hf_token)

    def _note_session_providers(self, opened: Any) -> None:
        """Record the provider the session *actually* got.

        `status().device` starts as the configured request ("auto"/"cpu"/"cuda") but the
        GUI and MCP `get_status` must show what will really execute — on a machine whose
        onnxruntime has no CUDA EP (or a Blackwell build without sm_120 kernels), "auto"
        silently lands on CPU. imgutils always appends CPUExecutionProvider as a
        fallback, so the first entry is the one that runs. Never raises.
        """
        try:
            providers = list(opened[0].get_providers())
        except Exception:
            return
        if providers:
            self._device = self.PROVIDER_DEVICES.get(providers[0], providers[0])

    def _ensure_yolo(self):
        """Build the backend: the on-premises bundle in front of the Hub (D26).

        The store itself is handed to the backend (not just a path) so that listing,
        resolution and reporting share one definition of "bundled". With an empty or
        absent bundle every lookup misses and behaviour is exactly upstream's.
        """
        with self._lock:
            if self._yolo is None:
                cls = _bundled_yolo_class()
                # The discovered token, not just the typed-in one: $HF_TOKEN and a token file are
                # as much the user's credential as a value in the panel, and handing imgutils None
                # while our own downloader used the discovered one made the two paths disagree.
                self._yolo = cls(self._repo_id, hf_token=self._token())
                self._yolo._init_bundled(self._store, listing_timeout=self._listing_timeout)
            return self._yolo

    def _unload_locked(self) -> None:
        had = self._yolo is not None
        if self._yolo is not None:
            try:
                self._yolo.clear()      # drops the cached InferenceSessions
            except Exception:
                pass
        self._yolo = None               # the wrapper held the store + the model lists
        self._names = None  # force a fresh repo glob after unload()
        self._names_offline = False
        if had:
            # Dropping the session is necessary but not sufficient: the freed arena memory stays
            # in glibc's pools unless it is asked for (P8.3, measured: 999 MB peak -> 808 MB on
            # unload alone -> 755 MB after gc + trim). Honest scope: this is the part that is
            # ours to return; what ONNX Runtime keeps in its process-wide state is not, and
            # `unload_engines` does not promise otherwise (tracking.md D62).
            try:
                import gc
                gc.collect()
                from ..core.memory import trim_heap
                trim_heap()
            except Exception:                                  # noqa: BLE001
                pass

    # -- public API ----------------------------------------------------------

    def refresh_models(self) -> list[str]:
        """Fetch (and cache) the repo's model names; fall back to KNOWN_MODELS.

        The fallback keeps the GUI usable when offline or unauthorized; auth
        problems still surface loudly at load()/detect() time. status().detail
        records why we fell back. Cached because `model_names` performs a network
        glob and `detect()` must not repeat it on every call.
        """
        with self._lock:
            if self._names is not None:
                return list(self._names)
            names: Optional[list[str]] = None
            if self._store.offline:
                # Nothing to ask: offline means "bundled weights + documented presets",
                # and the backend is not even constructed (no fsspec, no socket).
                names = list(dict.fromkeys(self._store.bundled_detection_variants()
                                           + list(KNOWN_MODELS)))
                self._names_offline = True
                self._detail = self._detail or "model list: offline (bundled + presets)"
            else:
                try:
                    raw = self._ensure_yolo().model_names
                    if isinstance(raw, (list, tuple)):  # OFFLINE sentinel is neither
                        names = [str(n) for n in raw]
                except Exception as exc:
                    self._detail = f"model list fallback ({type(exc).__name__}: {exc})"
                state = getattr(self._yolo, "listing_state", "ok")
                if state not in ("ok", "unset"):
                    self._names_offline = True   # the repo did not answer authoritatively
                    if not self._detail:
                        self._detail = (f"model list: {state} — answering from the bundle "
                                        f"and the built-in presets")
            if not names:  # None, empty, or imgutils OFFLINE sentinel
                names = list(KNOWN_MODELS)
                self._names_offline = True
                if not self._detail:
                    self._detail = "model list fallback (offline or sentinel)"
            ordered = [n for n in KNOWN_MODELS if n in names]
            ordered += sorted(set(names) - set(KNOWN_MODELS))
            self._names = ordered
            return list(ordered)

    def status(self) -> EngineStatus:
        """The base status, plus whether the variant list is a fallback (P9.2).

        Read from ``_names_offline`` — *not* from the ``model_list_is_fallback`` property below,
        which refreshes first. A status call must never be able to spend ten seconds on a socket:
        the GUI paints a badge from this, the MCP answers `get_status` with it, and a warm-up
        report reads it. What you get is the answer as it stands, which is the honest thing to
        print next to a badge anyway.
        """
        status = super().status()
        if status.model_list_is_fallback == bool(self._names_offline):
            return status
        return replace(status, model_list_is_fallback=bool(self._names_offline))

    @property
    def model_list_is_fallback(self) -> bool:
        """True when the model list came from the bundle/presets, not from the repo.

        This form *asks the repo first* (that is what makes "is it still down?" answerable). The
        passive answer — the one a badge, `get_status` or `--model-status` may read a hundred
        times without spending a second — is on `status().model_list_is_fallback` (P9.2).

        The GUI uses it to grey out "Hub-only" entries (``source == "hf"``).
        """
        self.refresh_models()
        return self._names_offline

    def list_models(self) -> list[dict[str, Any]]:
        names = self.refresh_models()
        bundled = set(self._store.bundled_detection_variants())
        return model_catalog(names, sources={n: ("bundled" if n in bundled else "hf")
                                             for n in names})

    def recommended_threshold(self, model_name: str) -> Optional[float]:
        """Repo `threshold.json` (F1-optimal) when the backend is live; preset otherwise.

        imgutils caches the value after the first read and `load()` already prefetched
        the file, so in practice this is a local read. Never raises: a dead backend or
        unknown model falls back to the documented preset (or None).
        """
        yolo = self._yolo
        getter = getattr(yolo, "_get_default_thresholds", None) if yolo is not None else None
        if callable(getter):
            try:
                value = getter(model_name)
                if value is not None:
                    return float(value)
            except Exception:
                pass
        return super().recommended_threshold(model_name)

    # -- a bundled file that will not open (P9.1) ---------------------------------------

    def _open_failed(self, model_name: str, bundled: Optional[Path], exc: BaseException,
                     progress: Optional[ProgressCallback] = None) -> None:
        """Diagnose a failed ONNX open; retry once via the Hub when *we* shipped the bad bytes.

        "Bundled" is decided by the file's size, so a copy that was interrupted — disk full, half
        a ``git clone``, a truncated USB transfer — reported ``"bundled": true`` and then failed
        inside onnxruntime with a parse error naming neither the bundle nor the fix. The bundle
        carries its own passport (``MANIFEST.json``, sha256 for every vendored file), so the
        honest answer is one hash away — taken here, on the failure path, and never on the way in:
        hashing 77-226 MB to answer a status question would tax every load to serve a rare bug.

        Returns normally only when a Hub copy opened successfully; otherwise raises. Nothing on
        disk is moved or deleted: a corrupt file stays exactly where the user put it.
        """
        base = _classify(exc, f"open session {model_name}")
        if bundled is None or base.code is not ErrorCode.ENGINE_LOAD_FAILED:
            raise base from exc
        from animetext_studio.core.model_store import verify_file
        try:
            check = verify_file(bundled, self._store.root)
        except Exception:                                    # a broken hasher must not hide the fault
            raise base from exc
        details = dict(base.details)
        details.update({
            "path": check["path"], "bundled": True, "size_bytes": check["size_bytes"],
            "expected": check["expected"], "got": check["got"],
            "weights_check": check["state"],
        })
        if check["state"] == "match":
            raise StudioError(
                ErrorCode.ENGINE_LOAD_FAILED,
                f"Cannot open {model_name}: the bundled weights are intact (their sha256 matches "
                "MANIFEST.json), so the file is not the problem — the ONNX runtime is.",
                {**details, "hint": INSTALL_HINT, "steps": [
                    "python -c \"import onnxruntime as o; "
                    "print(o.__version__, o.get_available_providers())\"",
                    "pip install --upgrade onnxruntime      # or onnxruntime-gpu for --device cuda",
                    "python scripts/fetch_models.py --verify",
                ]},
            ) from exc
        if check["state"] == "unrecorded":
            raise StudioError(
                ErrorCode.ENGINE_LOAD_FAILED,
                f"Cannot open the bundled weights for {model_name}, and MANIFEST.json has no "
                "entry for them, so their integrity cannot be confirmed either way.",
                {**details, "steps": [
                    "python scripts/fetch_models.py --verify",
                    f"python scripts/fetch_models.py --variants {model_name}   # re-vendor",
                ]},
            ) from exc
        # `mismatch`, or `absent` between the check and now: the bytes are not the vendored ones.
        recovered = None if self._store.offline else self._retry_via_hub(model_name, progress)
        if recovered is not None:
            self.recovered_via_hub[model_name] = recovered
            self._detail = (
                f"recovered from Hub: bundled {model_name}/model.onnx was corrupt "
                f"(sha256 {str(check['got'])[:12]}…, expected {str(check['expected'])[:12]}…)")
            report(progress, "load_model", 90,
                   f"{model_name}: bundled copy is corrupt — opened the Hub copy instead")
            return
        steps = [
            "python scripts/fetch_models.py --verify",
            f"python scripts/fetch_models.py --variants {model_name}   # re-vendor this variant",
        ]
        if self._store.offline:
            steps.append("offline: re-vendor the bundle, or unset offline mode to fetch this variant")
        raise StudioError(
            ErrorCode.ENGINE_LOAD_FAILED,
            f"Bundled weights for {model_name} are corrupt: the file is not the copy "
            "MANIFEST.json recorded, so it is not a usable variant."
            + ("" if self._store.offline else " (the Hub was tried and could not replace it.)"),
            {**details, "steps": steps},
        ) from exc

    @staticmethod
    def _register_local(yolo: Any, model_name: str, path: Any, *,
                        filenames: tuple[str, ...] = ("model.onnx",)) -> None:
        """Point imgutils' resolver at files we already located, so it stops reaching for the Hub.

        `override_files` is the base class' escape hatch: a `(name, filename)` entry makes its loader
        open that path instead of downloading. Registering a path we did not verify would be worse than
        not registering it, so absent and unreadable files are simply skipped and imgutils does its own
        thing -- which is what it used to do always, and why a cached model still cost a 401.
        """
        from pathlib import Path                      # lazy, as everywhere in this module
        if not path:
            return
        try:
            target = Path(path)
            if not target.is_file():
                return
        except OSError:
            return
        table = getattr(yolo, "override_files", None)
        if not isinstance(table, dict):
            return                                  # a backend without the hook: nothing to do
        for filename in filenames:
            table.setdefault((str(model_name), filename), target)

    def _retry_via_hub(self, model_name: str,
                       progress: Optional[ProgressCallback] = None) -> Optional[str]:
        """Fetch this variant from the repo and open *that* file. Returns its path, or None.

        The corrupt file is never deleted; the freshly downloaded path is remembered in the
        session's ``override_files`` so later loads on any thread skip the bad copy too.
        """
        from pathlib import Path                      # lazy, as everywhere in this module
        report(progress, "download", 0,
               f"{model_name}: bundled copy is corrupt, fetching from {self._repo_id}")
        try:
            path = _hf_download(self._repo_id, f"{model_name}/model.onnx", token=self._token())
        except Exception:
            return None
        yolo = self._ensure_yolo()
        opener = getattr(yolo, "_open_model", None)
        if not callable(opener):
            return None
        self._register_local(yolo, model_name, path)
        try:
            self._note_session_providers(opener(model_name))
        except Exception:
            getattr(yolo, "override_files", {}).pop(key, None)
            return None
        return str(path)

    def load(self, model_name: str, progress: Optional[ProgressCallback] = None) -> None:
        """Download (with progress) + open the ONNX session. Idempotent per model."""
        with self._lock:
            if model_name in self._loaded:
                report(progress, "load_model", 100, f"{model_name} already loaded")
                return
            self._state = EngineState.LOADING
            weights_path: Any = None
            try:
                aux_paths: dict[str, str] = {}
                bundled = self._store.detection_file(model_name, "model.onnx")
                weights_path = bundled
                if bundled is not None:
                    # On-premises weights: no network, no token, no cache to warm (D26).
                    report(progress, "load_model", 10, f"{model_name}: on-premises weights")
                elif self._store.offline:
                    self._store.require_detection_file(model_name)   # raises MODEL_NOT_FOUND
                else:
                    report(progress, "download", 0, f"{model_name}: model.onnx")
                    tqdm_class = _progress_tqdm(progress) if progress is not None else None
                    try:
                        weights_path = _hf_download(self._repo_id, f"{model_name}/model.onnx",
                                                    token=self._token(), tqdm_class=tqdm_class)
                    except Exception as exc:
                        raise _classify(exc, f"{self._repo_id}/{model_name}/model.onnx")
                    for aux in ("model_type.json", "threshold.json"):
                        try:
                            got = _hf_download(self._repo_id, f"{model_name}/{aux}",
                                                token=self._token())
                            if got:
                                aux_paths[aux] = got
                        except Exception:
                            pass  # optional metadata; imgutils tolerates absence
                # P14: a CUDA execution provider takes an arena of its own, so the room on the
                # card is checked before the session opens and the answer is said out loud.
                room = self._measure_room(weights_path)
                if room is not None and not room.use_cuda:
                    report(progress, "load_session", 10,
                           f"[!] {model_name}: {room.reason}"
                           + ("" if room.warn_only else " -- opening the session on the CPU"))
                report(progress, "load_session", 90, f"{model_name}: opening ONNX session")
                yolo = self._ensure_yolo()
                opener = getattr(yolo, "_open_model", None)
                if callable(opener):
                    # Tell imgutils WHICH FILE to open before asking it to open one. `_open_model`
                    # resolves a bare model name through its OWN downloader, so registering nothing
                    # here meant the file we had just resolved -- from disk, offline, no token -- was
                    # ignored in favour of `HEAD resolve/main/<variant>/model.onnx`, which a gated repo
                    # answers with 401. That is why `--doctor` said the weights were ready while the
                    # engine still failed: two downloaders, and only ours had been taught about the cache.
                    # `_retry_via_hub` already did this; `load()` was the path that forgot. The sidecars
                    # are registered too: an unregistered threshold.json costs another Hub round trip on
                    # every load, and on a gated repo that round trip is another 401 in the log.
                    self._register_local(yolo, model_name, weights_path)
                    for aux_name, aux_path in aux_paths.items():
                        self._register_local(yolo, model_name, aux_path, filenames=(aux_name,))
                    try:
                        self._note_session_providers(opener(model_name))
                    except Exception as exc:
                        # Raises, unless the bundled weights were the problem and the Hub could
                        # replace them (P9.1) — in which case the session is open and we carry on.
                        self._open_failed(model_name, bundled, exc, progress)
                self._loaded.add(model_name)
                self._state = EngineState.READY
                self._detail = ("" if room is None or room.use_cuda else
                                f"{room.reason}{' (warned only)' if room.warn_only else ' (session on cpu)'}")
                report(progress, "load_model", 100, f"{model_name} ready")
            except Exception as exc:
                self._state = EngineState.ERROR
                raise _classify(exc, f"load {model_name}")

    def detect(
        self,
        image: Image.Image,
        model_name: str,
        *,
        iou_threshold: float = 0.35,
        score_threshold: Optional[float] = 0.05,
        allow_dynamic: bool = False,
        progress: Optional[ProgressCallback] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> list[Detection]:
        """Run YOLO detection; returns Detection list sorted by score (desc).

        score_threshold=None -> repo-recommended F1-optimal threshold.
        """
        if not isinstance(image, Image.Image):
            raise StudioError(ErrorCode.INVALID_IMAGE, "Expected a PIL.Image.Image.")
        for label, value in (("iou_threshold", iou_threshold), ("score_threshold", score_threshold)):
            if value is not None and not (0.0 <= float(value) <= 1.0):
                raise StudioError(ErrorCode.INVALID_ARGUMENT, f"{label} must be in [0, 1], got {value!r}")
        with self._lock:
            check_cancel(cancel_event)
            available = set(self.refresh_models())
            if model_name not in available:
                raise StudioError(ErrorCode.MODEL_NOT_FOUND, f"Unknown model {model_name!r}.",
                                  {"available": sorted(available)})
            if model_name not in self._loaded:
                self.load(model_name, progress=progress)
            check_cancel(cancel_event)
            report(progress, "detect", 0, f"{model_name}: inferring")
            w, h = image.size
            try:
                raw = self._ensure_yolo().predict(
                    image, model_name,
                    conf_threshold=score_threshold,
                    iou_threshold=iou_threshold,
                    allow_dynamic=allow_dynamic,
                )
            except Exception as exc:
                raise _classify(exc, f"predict({model_name})")
            detections: list[Detection] = []
            for box, label, score in raw:
                bbox = BBox.from_tuple(box).clamped(w, h)
                if bbox.is_valid():
                    detections.append(Detection(bbox, str(label), float(score)))
            detections.sort(key=lambda d: (-d.score, d.bbox.y0, d.bbox.x0))
            self._note_inference()
            report(progress, "detect", 100, f"{len(detections)} text block(s)")
            return detections
