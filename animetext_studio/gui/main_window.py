"""The main window: controls on the left, input preview above the output, scrollable.

Layout follows PLAN §3 Part 5: the whole central body sits in a `QScrollArea`, so a 3000 px
scan at 100 % zoom scrolls both ways instead of being squeezed into nothing. The window
talks to **`JobManager` only** (through `JobBridge`): it never calls an engine, never
starts a thread, and derives its busy state from the job signals rather than from
statements around a call (see `gui/workers.py`).

The output area (Part 6) is the annotated `ResultCanvas` beside the block table and the
JSON pane, all three synced on the block id. `set_result()` / `clear_result()` are the only
ways a result enters the window — the headless path, a Generate click and (in P7) an MCP
`run_*` call all end up in the same two methods.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional, Union

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QFileDialog, QGroupBox, QHBoxLayout, QLabel,
    QMainWindow, QMenu, QProgressBar, QPushButton, QScrollArea, QSplitter, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .. import APP_NAME, __version__
from ..core import hf_token, weights_gate
from ..core.annotation import (CONTAINMENT_MARK, FLAG_MARKS, flag_marks, flag_note,
                               flagged_count)
from ..core.config import (
    KNOWN_MODELS, AppConfig, changed_config_keys, load_config_file, restart_required,
    save_config_file,
)
from ..core.imaging import describe, image_from_bytes, load_image, pil_to_qimage
from ..core.jobs import JobManager
from ..core.model_store import ModelStore, describe_hf_token
from ..core.pipeline import Pipeline
from ..core.results import Entry, ResultStore
from ..core.types import ErrorCode, ImageInfo, JobState, PipelineResult, StudioError
from ..engines.base import engines_badge_text, model_catalog, models_badge_text
from .canvas import ResultCanvas
from .controls import ControlPanel
from .json_pane import JsonPane
from .workers import JobBridge

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def _is_image_path(path: Union[str, Path]) -> bool:
    return Path(str(path)).suffix.lower() in IMAGE_SUFFIXES


def _weight_name(path: object, folder: object) -> str:
    """A copied file's name beside the folder it went into, for one line of report."""

    try:
        return str(Path(str(path)).relative_to(Path(str(folder))))
    except (ValueError, TypeError, RuntimeError):
        return str(path)


class MainWindow(QMainWindow):
    """Interactive shell: pick an image, press Generate, watch the job."""

    result_ready = Signal(object)        # PipelineResult (P6 listens to draw it)
    #: (names, error) from the model-list worker. The thread must not touch a widget, so it
    #: reports through this and the window repaints on its own thread (P9.2).
    model_list_ready = Signal(list, str)

    #: A copy into a local models folder (P13.3) also runs off the UI thread and reports back
    #: through this: tens of megabytes of copying is exactly the work a window must not do.
    weights_copy_ready = Signal(object)
    #: The weights check (:mod:`animetext_studio.core.weights_gate`) runs on its own thread
    #: and reports through this: a fetch of tens of megabytes must never look like a frozen
    #: window, and a thread that touches a widget is the bug pattern P9.2 named (P13.1).
    weights_check_ready = Signal(object)

    #: The result-1.2 observations, spelled out in one place (P8.6) so the table header and
    #: the summary tooltip cannot drift from what `flag_marks` actually paints.
    _flags_legend = (
        f"{FLAG_MARKS['possible_truncation']}  possible_truncation \u2014 the text may stop at "
        "max_new_tokens\n"
        f"{CONTAINMENT_MARK}n  contained_in block n \u2014 a larger box holds this one\n"
        "Both are also in the JSON document; nothing here changes it."
    )

    def __init__(self, manager: JobManager, config: Optional[AppConfig] = None, *,
                 mock: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("AnimeTextStudioMainWindow")
        self._manager = manager
        #: True between `start_preload()` and its finish (P8.3) — guards double preloads.
        self._preloading = False
        self._config = config or AppConfig.default()
        self._mock = mock
        self._image = None
        self._info: Optional[ImageInfo] = None
        self._payload: tuple = ()
        self._result = None
        self._syncing = False           # re-entrancy guard for the three-way selection sync

        # P15: a result belongs to its page, and the window shows one page. `_results` is the
        # map between them (every page analysed this session, plus the file on disk) and
        # `_shown_path` is the page on screen. When a settled job's page is not the one on
        # screen, its result is filed away and said about - never painted over the page the
        # operator moved to.
        self._results = ResultStore(self._config.results)
        self._shown_path = ""
        # A job's page is claimed when it is *submitted* and spent when it *settles*, and the
        # two are not the same moment: the finished signal is queued, so a settle can be
        # delivered after the operator has already submitted the next page. A single slot
        # would then file the earlier page's result under the later one (seen in a smoke run:
        # two pages, one file on disk). One claim per running job, spent in order - exact,
        # because the single-flight rule (D43) means jobs settle in the order they claimed.
        self._claims: list[str] = []

        self.setWindowTitle(f"{APP_NAME} {__version__}" + ("  [mock]" if mock else ""))
        self.resize(1280, 860)          # the layout target from PLAN; splitters do the rest
        self.setAcceptDrops(True)
        self._bridge = JobBridge(manager, self)
        self._bridge.progress.connect(self._on_progress)
        self._bridge.finished.connect(self._on_finished)
        self._bridge.failed.connect(self._on_failed)
        self._bridge.cancelled.connect(self._on_cancelled)
        self._bridge.warmup_done.connect(self._on_warmup_done)

        self._build_body()
        self._build_toolbar()
        self._build_statusbar()
        #: P10.4: the dataset browser is a dock, not another column in a panel that was already
        #: 380 px wide, and its queue is the window's own list of paths (see `gui/dataset.py`).
        self._queue: list = []
        self._queue_total = 0
        self._queue_failed = 0
        self._queue_done = 0
        self._queue_current = ""
        self._queue_pumping = False
        #: True from "queued" until the last queued page settles: what makes the closing
        #: "batch finished" line a fact about the batch instead of a line that follows any error.
        self._queue_open = False
        self._dataset_dock = None
        self._build_dataset_dock()
        # P9.2: the listing worker reports through this signal — it must not touch a widget from
        # its own thread, and the window is the only thing that knows which widgets exist.
        self.model_list_ready.connect(self.on_model_list)
        self.weights_check_ready.connect(self._on_weights_check)
        self.weights_copy_ready.connect(self._on_weights_copy)

        QShortcut(QKeySequence("Ctrl+V"), self, activated=self.paste_from_clipboard)
        self.panel.set_models(self._startup_catalog(), offline=bool(self._config.paths.offline))
        self.panel.apply_config(self._config)
        self._apply_view_settings()
        self._set_busy(False)
        self.refresh_engine_badge()
        self.panel.set_hf_token_state(self.describe_hf_token())
        self._refresh_download_all()
        self._describe_weights()
        self._say("Drop an image, press Ctrl+V, or use Browse. Then Generate.")

    # -- public API (tests now, the MCP bridge in P7) ------------------------

    @property
    def controls(self) -> ControlPanel:
        """The control panel (P7 sets/reads widgets through it)."""
        return self.panel

    @property
    def job_bridge(self) -> JobBridge:
        return self._bridge

    @property
    def job_manager(self) -> JobManager:
        return self._manager

    def refresh_engine_badge(self) -> None:
        """Repaint the engines badge from the engines themselves (P8).

        Called at the two moments the answer can change: when a job ends, and when an MCP
        `unload_engines` call empties them. The window never owns an engine — only the
        `JobManager` does — so it asks instead of remembering, and never raises: a badge
        must not be able to break a run.
        """
        try:
            detection = self._manager.detection.status()
            text = engines_badge_text(detection, self._manager.ocr.status())
            # Same status object, second question: the engines may be perfectly ready while the
            # list of variants they offer is a fallback (P9.2).
            models = models_badge_text(detection)
            detail = str(getattr(detection, "detail", "") or "")
        except Exception:                                          # noqa: BLE001
            text, models, detail = "engines: ?", "", ""
        self.panel.set_engine_status(text)
        self.panel.set_model_list_status(models, detail)

    @property
    def has_image(self) -> bool:
        return self._image is not None

    @property
    def is_mock(self) -> bool:
        return self._mock

    @property
    def canvas(self) -> ResultCanvas:
        """The annotated view (P7: `render_annotated_image` reads its style and export)."""
        return self._canvas

    @property
    def json_pane(self) -> JsonPane:
        """The JSON view; `copy_all()` is what the MCP document tools mirror."""
        return self._json_pane

    @property
    def current_result(self):
        return self._result

    @property
    def image(self):
        """The loaded PIL image (P7: the MCP layer reads the page through here)."""
        return self._image

    @property
    def image_info(self) -> Optional[ImageInfo]:
        """Where those pixels came from (`ImageInfo`, or None before the first load)."""
        return self._info

    @property
    def config(self) -> AppConfig:
        """The live config object. Write it with `set_config()` only."""
        return self._config

    # -- construction -------------------------------------------------------

    #: The listing thread, while it is running (P9.2). Class-level default so the window is
    #: correct before `__init__` reaches the toolbar.
    _listing_worker: Optional[threading.Thread] = None

    def _startup_catalog(self) -> list[dict]:
        """Model list from the on-disk bundle — no network at window startup (D27)."""
        return self._catalog_for(list(KNOWN_MODELS))

    def _catalog_for(self, names: list[str]) -> list[dict]:
        """The same catalog, for any list of names: which of them are on disk is the store's."""
        store = ModelStore(self._config.paths.models_dir, offline=self._config.paths.offline)
        bundled = set(store.bundled_detection_variants())
        sources = {n: ("bundled" if n in bundled else "hf") for n in names}
        return model_catalog(list(names), sources)

    def _describe_weights(self) -> None:
        """Say on screen where the weights are, because a fresh clone has none in the project.

        The bundle sits in front of the Hub (D26) and the repository publishes no weights (D95),
        so the honest first-run state is "nothing in the models folder, and the app works anyway".
        That reads like magic until the second half is said out loud: the files came out of the
        Hugging Face cache, somewhere else in the home directory, and one command would put them
        where the user was looking for them.
        """
        store = ModelStore(self._config.paths.models_dir, offline=self._config.paths.offline)
        try:
            status = store.status()
        except Exception:                                        # never let a hint break a window
            return
        here = str(status.get("models_dir") or store.root)
        have = list(status.get("detection_bundled") or [])
        self.refresh_weights_destination()
        if have:
            self.panel.set_weights_hint(f"{len(have)} detection variant(s) on disk: {here}")
            return
        cache = os.environ.get("HF_HUB_CACHE") or os.path.expanduser("~/.cache/huggingface/hub")
        if status.get("offline"):
            self.panel.set_weights_hint(
                f"[!] offline, and no weights in {here} — nothing can run. "
                "Run: python scripts/fetch_models.py")
            return
        local = weights_gate.resolve_local_dir(self._config.paths.weights_local)
        keep = (f"they will be kept in {local}" if local is not None else
                f"they are fetched into the Hugging Face cache ({cache}) as needed. To keep "
                "them somewhere you choose instead: the switch above, or "
                "python scripts/fetch_models.py")
        self.panel.set_weights_hint(f"[!] no weights in {here} yet — {keep}")

    def refresh_model_list(self) -> None:
        """Ask the repo for its variants again — a user action, never a startup one (P9.2).

        D27 keeps the network out of window construction, which is right, and leaves a window
        opened on a train holding the preset list forever. This is the missing half: one bounded
        listing (the engine already caps it at 10 s), on a worker thread, reported whichever way
        it goes. Nothing is downloaded and no file is replaced — only the *names* are re-read, and
        the fifth badge repaints from the answer.
        """
        if self._listing_worker is not None and self._listing_worker.is_alive():
            self.status_label.setText("model list: refresh already running")
            return
        self.refresh_models_button.setEnabled(False)
        self.status_label.setText("model list: asking the repo…")

        def work() -> None:
            try:
                names, error = list(self._manager.detection.refresh_models()), ""
            except Exception as exc:                                     # noqa: BLE001
                names, error = [], f"{type(exc).__name__}: {exc}"
            self.model_list_ready.emit(names, error)

        self._listing_worker = threading.Thread(target=work, daemon=True, name="model-list")
        self._listing_worker.start()

    def on_model_list(self, names: list[str], error: str) -> None:
        """Repaint the combo and the badge from a finished listing (runs on the UI thread)."""
        self._listing_worker = None
        self.refresh_models_button.setEnabled(True)
        status = None
        try:
            status = self._manager.detection.status()
        except Exception:                                                # noqa: BLE001
            pass
        if error:
            self.status_label.setText(f"model list: refresh failed — {error}")
        else:
            wanted = self.panel.model_combo.currentText()
            self.panel.set_models(self._catalog_for(names or list(KNOWN_MODELS)),
                                  offline=bool(self._config.paths.offline))
            index = self.panel.model_combo.findText(wanted)
            if index >= 0:                       # a refresh must not silently change the selection
                self.panel.model_combo.setCurrentIndex(index)
            self.status_label.setText(
                f"model list: {len(names)} variants" + ("" if names else " (none answered)"))
        self.refresh_engine_badge()              # the badge is the answer to what just happened
        if status is not None and not error and not getattr(status, "model_list_is_fallback", False):
            self.status_label.setText(self.status_label.text() + " from the repo")

    def _build_body(self) -> None:
        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setCentralWidget(self.scroll)

        body = QWidget(self.scroll)
        self.scroll.setWidget(body)
        row = QHBoxLayout(body)

        self.panel = ControlPanel(self._config, body, mock=self._mock)
        # P10.1: 300–380 px was chosen before the panel had an address to show. A URL is the one
        # string in this column that cannot be abbreviated, so the column grew to fit it; the
        # endpoint line also wraps, so a long host name is still readable rather than clipped.
        self.panel.setMinimumWidth(330)
        self.panel.setMaximumWidth(440)
        self.panel.generate_requested.connect(self.run_now)
        self.panel.cancel_requested.connect(self.cancel)
        self.panel.export_requested.connect(self.export_config)
        self.panel.import_requested.connect(self.import_config)
        # The panel owns the `gui.*` widgets, the canvas draws them: one connection, so a
        # tick, a slider drag or an imported config all reach the canvas the same way.
        self.panel.view_changed.connect(self._apply_view_settings)
        self.panel.mcp_copy_requested.connect(self.copy_mcp_endpoint)
        self.panel.mcp_bind_requested.connect(self.apply_mcp_bind)
        self.panel.mcp_profile_requested.connect(self.apply_mcp_profile)
        self.panel.hf_token_requested.connect(self.apply_hf_token)
        # A token typed into Access is worth checking against the disk straight away: it is
        # most likely being typed *because* the weights were refused (P13.1).
        self.panel.hf_token_requested.connect(self._weights_token_offered)
        self.panel.weights_action_requested.connect(self._on_weights_action)
        self.panel.download_all_requested.connect(self.download_all_models)
        # P13.3: the same switch the config key always described, now on screen. Applying it
        # decides where the NEXT bytes go; it never rearranges what is already here.
        self.panel.weights_destination_requested.connect(self.apply_weights_destination)
        self.panel.weights_copy_requested.connect(self.copy_weights_local)
        self.panel.weights_browse_requested.connect(self.pick_weights_folder)
        row.addWidget(self.panel)

        self.splitter = QSplitter(Qt.Orientation.Vertical, body)
        row.addWidget(self.splitter, 1)
        self.splitter.addWidget(self._input_group())
        self.splitter.addWidget(self._output_group())
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)

    def _input_group(self) -> QWidget:
        box = QGroupBox("Input", self.splitter)
        layout = QVBoxLayout(box)
        self.image_scroll = QScrollArea(box)
        self.image_scroll.setWidgetResizable(True)
        self.image_label = QLabel("no image", self.image_scroll)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumHeight(220)
        self.image_scroll.setWidget(self.image_label)
        layout.addWidget(self.image_scroll, 1)
        self.caption_label = QLabel("", box)
        self.caption_label.setObjectName("caption")
        layout.addWidget(self.caption_label)
        return box

    def _output_group(self) -> QWidget:
        """Summary line, then the canvas beside (block table over the JSON pane).

        Three views of one result, all keyed on the block id: the canvas is where the eye
        is, the table is where the count is, the JSON pane is what gets copied. Clicking
        any of them selects the block in the other two.
        """
        box = QGroupBox("Output", self.splitter)
        layout = QVBoxLayout(box)
        self.summary_label = QLabel("no result yet", box)
        layout.addWidget(self.summary_label)

        columns = QSplitter(Qt.Orientation.Horizontal, box)
        self._canvas = ResultCanvas(columns, gui_config=self._config.gui)
        columns.addWidget(self._canvas)

        right = QSplitter(Qt.Orientation.Vertical, columns)
        self.block_tree = QTreeWidget(right)
        # The 4th column carries the result-1.2 observations (P8.6): ⚠ = possible_truncation,
        # ⊂n = contained_in block n. The header spells them out because the glyphs alone are
        # a private alphabet, and the row tooltip says what to do about them.
        self.block_tree.setHeaderLabels(["#", "score", "text / error", "flags"])
        # `headerItem()`, not `header()`: QHeaderView.setToolTip(section) shadows the
        # two-argument QWidget form, so the per-column tooltip has to go on the header item.
        self.block_tree.headerItem().setToolTip(3, self._flags_legend)
        self.block_tree.setColumnWidth(3, 52)
        self.block_tree.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.block_tree.setRootIsDecorated(False)
        self.block_tree.itemSelectionChanged.connect(self._on_table_selection)
        # P9.3: the table is where a flag becomes an action. Right-click one row (or several) and
        # read that box again — the detector is not asked twice, and the rest of the page stands.
        self.block_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.block_tree.customContextMenuRequested.connect(self._block_menu)
        right.addWidget(self.block_tree)
        self._json_pane = JsonPane(right)
        right.addWidget(self._json_pane)
        right.setStretchFactor(0, 2)
        right.setStretchFactor(1, 3)

        columns.addWidget(right)
        columns.setStretchFactor(0, 3)
        columns.setStretchFactor(1, 2)
        layout.addWidget(columns, 1)

        self._canvas.block_selected.connect(self._on_canvas_selection)
        self._canvas.zoom_changed.connect(self.panel.set_view_zoom)
        self._canvas.annotated_saved.connect(
            lambda path: self._say(f"Annotated PNG written to {path}"))
        self._json_pane.copied.connect(self._say)
        self._json_pane.saved.connect(lambda path: self._say(f"Result JSON written to {path}"))
        return box

    def _build_toolbar(self) -> None:
        bar = self.addToolBar("main")
        bar.setMovable(False)
        self.browse_button = QPushButton("Browse…", bar)
        self.browse_button.clicked.connect(self.browse)
        bar.addWidget(self.browse_button)
        self.run_button = QPushButton("Generate", bar)
        self.run_button.clicked.connect(self.run_now)
        bar.addWidget(self.run_button)
        self.cancel_tool_button = QPushButton("Cancel", bar)
        self.cancel_tool_button.clicked.connect(self.cancel)
        bar.addWidget(self.cancel_tool_button)
        bar.addSeparator()
        # Both targets take an optional `path`, and `clicked` carries a `checked` bool:
        # connecting them directly handed the toolbar's `False` to `path`, so Export wrote
        # a file named "False" and Import tried to read one (T9 — only a real click shows
        # this, never a test that passes a path).
        # Named (not a loop) so the MCP activity dock can flash exactly the button a tool
        # touched — `export_config` flashes Export, `import_config` flashes Import.
        self.export_button = QPushButton("Export config…", bar)
        self.export_button.clicked.connect(self._export_button_pressed)
        bar.addWidget(self.export_button)
        self.import_button = QPushButton("Import config…", bar)
        self.import_button.clicked.connect(self._import_button_pressed)
        bar.addWidget(self.import_button)
        bar.addSeparator()
        #: P9.2: the escape from the fifth badge. Startup stays network-free (D27), so this is
        #: where a user says "ask again" — and the only place the window reaches the repo at all.
        self.refresh_models_button = QPushButton("Refresh models", bar)
        self.refresh_models_button.clicked.connect(lambda: self.refresh_model_list())
        bar.addWidget(self.refresh_models_button)
        bar.addSeparator()
        #: P10.4: the dataset browser is a dock, and a dock nobody can find is not a feature.
        #: The button opens a folder when nothing is listed yet, and shows/hides the list after.
        self.dataset_button = QPushButton("Files", bar)
        self.dataset_button.setCheckable(True)
        self.dataset_button.setToolTip("Browse a folder of images: click a name to show it, "
                                       "select some and queue them to process")
        self.dataset_button.clicked.connect(self._dataset_button_pressed)
        bar.addWidget(self.dataset_button)

    def _dataset_button_pressed(self, _checked: bool = False) -> None:
        """Toolbar slot: `clicked` carries a bool, and `open_dataset_folder` reads it as a path."""
        if self._dataset_dock is None:
            return
        if self._dataset_dock.entry_count():
            self._dataset_dock.setVisible(not self._dataset_dock.isVisible())
            self.dataset_button.setChecked(self._dataset_dock.isVisible())
        else:
            # Nothing listed yet. The window almost always knows a folder — it is the one an image
            # was just opened from, or the one `Browse…` last remembered — so list that instead of
            # answering "Show me the folder" with a file dialog (P16). With no known folder there is
            # nothing to list, and only then does the dialog make sense.
            known = str(self._config.paths.last_image_dir or "").strip()
            if known and Path(known).is_dir() and self.open_dataset_folder(known):
                self.dataset_button.setChecked(True)
            elif self.open_dataset_folder():
                self.dataset_button.setChecked(True)

    def _build_statusbar(self) -> None:
        bar = self.statusBar()
        self.status_label = QLabel("", bar)
        # Selectable, because this is where faults land and a status bar is not a thing one
        # retypes. "ENGINE_LOAD_FAILED: ..." had to be transcribed by hand to be reported at all;
        # mouse and keyboard selection costs nothing and the text is never a control.
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse
                                                  | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        self.status_label.setToolTip(
            "What the app is doing, and why when it fails. Select and copy — Ctrl+C once selected.")
        bar.addWidget(self.status_label, 1)
        self.stage_label = QLabel("", bar)
        bar.addPermanentWidget(self.stage_label)
        self.progress = QProgressBar(bar)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        self.progress.setFixedWidth(220)
        bar.addPermanentWidget(self.progress)

    # -- image input --------------------------------------------------------

    def browse(self) -> None:
        start = self._config.paths.last_image_dir or str(Path.cwd())
        path, _ = QFileDialog.getOpenFileName(
            self, "Open scan", start,
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff);;All files (*)")
        if path:
            self.load_path(path)

    def load_path(self, path: Union[str, Path], *, source: str = "file") -> bool:
        """Load a file. `source` records provenance in the result document
        (`"file"` for a human, `"mcp-path"` for a remote call — see IMAGE_SOURCES)."""
        try:
            image, info = load_image(path, source=source)
        except StudioError as exc:
            self._on_failed(exc)
            return False
        self._payload = ("path", str(path))
        self._config.paths.last_image_dir = str(Path(str(path)).parent)
        # The dock's `Folder…` follows the same memory, so the two never open on different places.
        if self._dataset_dock is not None:
            self._dataset_dock.set_start_folder(Path(str(path)).parent)
        # Recall is the human door's convenience (P15). A harness that calls `load_image`
        # then `get_result` expects the answer it has always got — NO_IMAGE until it runs
        # something — so the MCP door is not handed yesterday's document by the window.
        return self._accept_image(image, info, path=str(path),
                                  recall=not str(source).startswith("mcp"))

    def load_bytes(self, data: bytes, *, file_name: Optional[str] = None,
                   source: str = "clipboard") -> bool:
        try:
            image, info = image_from_bytes(data, file_name=file_name, source=source)
        except StudioError as exc:
            self._on_failed(exc)
            return False
        self._payload = ("bytes", data, file_name)
        return self._accept_image(image, info)

    def paste_from_clipboard(self) -> bool:
        """Ctrl+V: a copied image, or a file whose URL is on the clipboard.

        Qt hands us whatever pixel format the source used; `qimage_to_pil` accepts only
        `Format_RGB888` (D31), so the conversion is *this* layer's job, at the paste site.
        """
        clipboard = QGuiApplication.clipboard()
        if clipboard is None:
            return False
        urls = clipboard.mimeData().urls() if clipboard.mimeData().hasUrls() else []
        for url in urls:
            if url.isLocalFile() and _is_image_path(url.toLocalFile()):
                return self.load_path(url.toLocalFile())
        from PySide6.QtGui import QImage
        from ..core.imaging import qimage_to_pil

        source = clipboard.image()
        if source.isNull():
            self._say("Clipboard has no image (copy a file or a screenshot instead).")
            return False
        if source.format() != QImage.Format.Format_RGB888:
            source = source.convertToFormat(QImage.Format.Format_RGB888)
        try:
            image = qimage_to_pil(source)
        except StudioError as exc:
            self._on_failed(exc)
            return False
        # `_accept_image` (not a hand-rolled preview update) is what sets `_image`: a paste
        # that only set `_info` would show one picture and run another.
        self._payload = ("pil", image)
        return self._accept_image(image, describe(image, source="clipboard", file_name=None))

    def _accept_image(self, image, info: ImageInfo, *, path: Optional[str] = None,
                      recall: bool = True) -> bool:
        self._image, self._info = image, info
        self._shown_path = str(path) if path else ""
        # The Save dialog opens where this page's results live, not in whatever the process's
        # working directory happens to be (P16). Only when the page came from a file: a pasted
        # image has no folder to belong to, and guessing the last one would be worse than the
        # dialog asking.
        self._json_pane.set_start_dir(self._results.directory_for(path) if path else None)
        self.clear_result()          # boxes from the previous page must not follow this one
        self._show_preview()
        self.panel.generate_button.setEnabled(True)
        recalled = self._recall_into_view() if recall else None
        if recalled is not None:
            return True
        self._say(f"Loaded {info.file_name or info.source} "
                  f"({info.width}×{info.height} px)")
        return True

    def _recall_into_view(self) -> Optional[Entry]:
        """Show what this page already has, if it has anything (P15.1).

        Clicking a name in the browser is a question about that page, and the honest answer
        may be an analysis from five minutes ago, from yesterday's run, or none. The status
        line always says which, because a result shown without its provenance is how a stale
        analysis gets believed.
        """

        entry = self._results.recall(self._shown_path) if self._shown_path else None
        if entry is None:
            return None
        self.set_result(entry.result)
        where = {"run": "analysed this session", "memory": "analysed this session",
                 "disk": f"read from {Path(entry.saved_to or '?').name}"}[entry.origin]
        note = f" — {where}"
        if entry.stale:
            note += " · the file has changed since"
        self.status_label.setText(f"{entry.result.block_count} block(s) for "
                                  f"{self._info.file_name if self._info else ''}{note}")
        return entry

    def save_all_results(self) -> list:
        """Commit every page analysed this session (the batch's save-all, P15.3 d)."""

        self._results.settings = self._config.results
        writes = self._results.write_all()
        good = [w for w in writes if w.ok]
        kept = [w for w in writes if w.action == "kept both"]
        skipped = [w for w in writes if w.action == "skipped"]
        bad = [w for w in writes if not w.ok]
        self._say(f"saved {len(good)} result(s)"
                  + (f", {len(kept)} filed aside under new names" if kept else "")
                  + (f", {len(skipped)} left alone" if skipped else "")
                  + (f", {len(bad)} failed ({bad[0].detail})" if bad else ""))
        for item in kept:
            self._say(f"{Path(item.target).name}: {item.detail}")
        return writes

    def _show_preview(self) -> None:
        if self._image is None:
            return
        try:
            qimage = pil_to_qimage(self._image)
        except StudioError as exc:              # PySide6 missing: we are the GUI, so no
            self._on_failed(exc)
            return
        pixmap = QPixmap.fromImage(qimage)
        self.image_label.setPixmap(pixmap)
        self.image_label.setMinimumSize(pixmap.size())
        if self._info is not None:
            self.caption_label.setText(
                f"{self._info.file_name or self._info.source} · "
                f"{self._info.width}×{self._info.height} px · "
                f"sha256 {self._info.sha256[:12]}")

    # -- drag & drop --------------------------------------------------------

    def dragEnterEvent(self, event) -> None:                      # noqa: N802 (Qt API)
        mime = event.mimeData()
        if mime.hasUrls() and any(u.isLocalFile() and _is_image_path(u.toLocalFile())
                                  for u in mime.urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:                           # noqa: N802 (Qt API)
        for url in event.mimeData().urls():
            local = url.toLocalFile()
            if url.isLocalFile() and _is_image_path(local):
                self.load_path(local)
                event.acceptProposedAction()
                return

    # -- running ------------------------------------------------------------

    def run_now(self) -> bool:
        if self._image is None:
            self._on_failed(StudioError(ErrorCode.NO_IMAGE, "Load an image first.",
                                        {"hint": "Browse, drop a file, or press Ctrl+V"}))
            return False
        config = self.panel.collect_into(self._config)
        self._config = config
        self._results.settings = config.results        # the panel's answers, this run
        self._manager.pipeline = Pipeline(self._manager.detection, self._manager.ocr, config)
        kind = self._payload[0] if self._payload else "pil"
        if kind == "path":
            return self._submit(self._bridge.start_file(self._payload[1]))
        if kind == "bytes":
            return self._submit(self._bridge.start_bytes(
                self._payload[1], file_name=self._payload[2], source="clipboard"))
        # a pasted QImage: re-encode once so the job path is identical to a file/bytes run
        from ..core.imaging import to_png_bytes

        return self._submit(self._bridge.start_bytes(to_png_bytes(self._image),
                                                     file_name=None, source="clipboard"))

    def _submit(self, started: bool) -> bool:
        """Claim the page for a job that actually started (P15).

        A refused submission never settles, so a claim taken for it would stay in the queue and
        mis-file the next job's result against the wrong page.
        """

        if started:
            self._claims.append(self._shown_path)
        return bool(started)

    def cancel(self) -> bool:
        """Stop the running page — and the batch with it (P10.4).

        One button, one meaning. If Cancel left forty queued pages behind, the button would
        start the next thing the user just said to stop; `stop_queue` is the separate, explicit
        action for "this page only" (which is what Cancel *does* mean when nothing is queued).
        """
        if self._queue:
            self.stop_queue()
        return self._bridge.cancel()

    # -- job signals --------------------------------------------------------

    def _on_progress(self, state) -> None:
        self.progress.setVisible(state.state in (JobState.RUNNING, JobState.CANCELLING))
        self.progress.setValue(int(round(state.percent)))
        self.stage_label.setText(state.stage)
        if state.message:
            self.status_label.setText(state.message)
        self._set_busy(state.state in (JobState.RUNNING, JobState.CANCELLING))

    def _on_finished(self, result: PipelineResult) -> None:
        self._set_busy(False)
        # A job started by the window claims its page up front; one started by the MCP door
        # has not, and for it the page the window is showing *is* the page that ran.
        # A claim exists only for a job this window started; the harness's jobs have none, and
        # for them the page the window is showing *is* the page that ran.
        claimed = bool(self._claims)
        path = self._claims.pop(0) if claimed else self._shown_path
        entry = None
        if path and claimed:                           # a page we can file and re-find
            entry = self._results.remember(path, result)
            if self._config.results.autosave:
                write = self._results.write(path, result=result)
                if write.ok:
                    entry = self._results.get(path) or entry
                    if write.action == "kept both":
                        self._say(write.detail)
        if self._shown_path and path and self._shown_path != path:
            # The operator moved on while this was running. The work is kept, not displayed:
            # painting it here is the stale-output bug the review was about.
            self._say(f"{Path(path).name}: {result.block_count} block(s) — saved, "
                      f"not shown (you are looking at another page)")
            self._queue_settled(ok=True)
            self.refresh_engine_badge()
            return
        self.set_result(result)
        self.result_ready.emit(result)
        self.refresh_engine_badge()      # a run is what loads the engines (P8)
        self._say(f"{result.block_count} block(s) · detect {result.timing_ms.detect} ms · "
                  f"ocr {result.timing_ms.ocr} ms")
        self._queue_settled(ok=True)     # P10.4: the batch continues from here

    def _on_failed(self, error: StudioError) -> None:
        self._set_busy(False)
        if self._claims:
            self._claims.pop(0)        # a failed job files nothing (P15)
        self.refresh_engine_badge()      # a failed load is exactly when the state matters
        self._say(f"{error.code.value}: {error.message}")
        self._queue_settled(ok=False)    # one bad page does not end a batch

    def _on_cancelled(self) -> None:
        if self._claims:
            self._claims.pop(0)        # a cancelled job files nothing (P15)
        self._set_busy(False)
        self.refresh_engine_badge()
        self._say("Cancelled.")
        self._queue_current = ""
        self._queue_open = False
        self._refresh_queue_line()       # Cancel cleared the queue; nothing is waiting

    # -- engine warm-up (P8.3) ----------------------------------------------

    def start_preload(self, *, probe: bool = True) -> bool:
        """`--preload`: warm both engines now, on the job worker. Never blocks the window.

        It is a job, so the progress bar shows `warmup`, Cancel works, and a second caller gets
        `BUSY` instead of a second load. The window itself does no loading: `gui/app.py` decides
        whether to ask (and skips it under `--mock`, where there is nothing to warm).
        """
        if self._preloading:
            return False
        ok = self._bridge.start_warmup(probe=probe)
        if ok:
            self._preloading = True
            self._say("preload: warming engines…")
        return ok

    def _on_warmup_done(self, report) -> None:
        """Warm-up finished: say what actually happened, then let the badge prove it."""
        self._preloading = False
        self.refresh_engine_badge()      # the badge reads `status()`, which now knows it is warm
        self._say(report.summary() if report is not None else "warm-up finished")

    # -- the weights gate (P13.1) ------------------------------------------

    def start_weights_check(self, *, finish_partial: bool = False,
                            fetch_ocr: bool = False) -> bool:
        """Prove the detection weights are really on disk, before a job could be run.

        :func:`animetext_studio.core.weights_gate.ensure_weights` on a worker thread: the disk
        is the only witness (D111), a partial download is offered rather than deleted (D113),
        and every path it removes is reported (D112). The window comes up whatever this finds,
        and ``gui/app.py`` decides whether to ask at all.
        """

        if getattr(self, "_weights_checking", False):
            return False
        self._weights_checking = True
        cfg = self._config
        store = ModelStore(cfg.paths.models_dir, offline=cfg.paths.offline)
        variant = str(cfg.detection.model or "").strip()
        local = str(cfg.paths.weights_local or "").strip()
        token = getattr(self, "_weights_token", None)
        self._say("checking detection weights on disk\u2026")

        def work() -> None:
            try:
                report: object = weights_gate.ensure_weights(
                    [variant] if variant else None,
                    store=store,
                    offline=True if cfg.paths.offline else None,
                    fetch=not cfg.paths.offline,
                    token=token,
                    finish_partial=finish_partial,
                    with_ocr=True,          # a job needs both sets; report them together (P17.2)
                    fetch_ocr=fetch_ocr,
                    local_dir=weights_gate.resolve_local_dir(local))
            except Exception as exc:                                # noqa: BLE001
                report = exc            # carried to the UI thread, never raised into a widget
            self.weights_check_ready.emit(report)

        threading.Thread(target=work, name="weights-check", daemon=True).start()
        return True

    def _weights_token_offered(self, token: str) -> None:
        """Remember the typed token for the check only: it never enters the config (D11)."""

        self._weights_token = str(token or "").strip() or None
        self._refresh_download_all()
        if self._weights_token:
            self.start_weights_check()

    def _on_weights_check(self, report: object) -> None:
        """The disk has spoken: say it plainly and offer the one thing it asks for (P13.1)."""

        self._weights_checking = False
        self._downloading_all = False
        self.panel.set_download_all_busy(False)
        if not isinstance(report, weights_gate.Report):
            detail = (f"{type(report).__name__}: {report}" if isinstance(report, BaseException)
                      else str(report))
            self._say(f"[!] weights check could not run \u2014 {detail[:180]}")
            return
        lines = weights_gate.screen_lines(report)
        self._say(lines[0] if len(lines) == 1 else f"{lines[0]} \u2014 {lines[1]}")
        if report.cleaned:
            self._say(f"{lines[0]} \u2014 removed {len(report.cleaned)} cache entr"
                      f"{'y' if len(report.cleaned) == 1 else 'ies'} that claimed weights "
                      f"without holding them")
        if report.ok and getattr(report, "ocr_state", "ready") in ("", "ready"):
            where = report.files[0].where if report.files else weights_gate.READY
            self.panel.set_weights_hint(f"detection weights ready \u2014 read from "
                                        f"{where}")
            return
        if report.ok:
            # Detection is fine and the OCR snapshot is not (P17.2). Returning "ready" here
            # would be true of half the job, and the offer is the other half.
            self.panel.set_weights_hint(
                f"[!] {(lines[-1] if lines else 'ocr weights missing')[:400]}",
                weights_gate.gui_action_for(report))
            self.panel.set_weights_destination_state(self.describe_weights_destination())
            return
        # The gate computes one next step; the panel turns it into a link rather than a
        # sentence the operator has to read, remember and type somewhere else (P13.1).
        self.panel.set_weights_hint(f"[!] {(lines[-1] if len(lines) > 1 else lines[0])[:400]}",
                                    weights_gate.gui_action_for(report))
        # The line under the switch counts what is in the folder, and a fetch may have just
        # put something there. It is a separate label, so it can be true without nudging the
        # sentence above it out of the way.
        self.panel.set_weights_destination_state(self.describe_weights_destination())

    def _on_weights_action(self, key: str) -> None:
        """The offer under the model list was clicked (P13.1)."""

        key = str(key or "")
        if key == "resume":
            self._say("finishing the download \u2014 the bytes already fetched are kept")
            self.start_weights_check(finish_partial=True)
        elif key == "token":
            self._say("a Hugging Face *read* token: https://huggingface.co/settings/tokens "
                      "\u2014 grant the access request on the model page too, then press "
                      "Use token")
            self.panel.focus_hf_token()
        elif key == "ocr-fetch":
            self._say("fetching the OCR snapshot at the pinned revision \u2014 the public repo "
                      "needs no token")
            self.start_weights_check(fetch_ocr=True)

    # -- P18: one button for "get me every model" ---------------------------

    def _refresh_download_all(self) -> None:
        """The button exists only when a token does: without one the gated repo answers 401."""

        token = getattr(self, "_weights_token", None)
        if not token:
            try:
                token, _source = hf_token.find_token()
            except Exception:                                    # noqa: BLE001
                token = None
        self.panel.set_download_all_enabled(bool(token))

    def download_all_models(self) -> bool:
        """Fetch every detection variant and the OCR snapshot in one gesture (P18).

        The gate does the work and is the only thing that talks to the hub: it reports what the
        disk holds, removes metadata claiming files it does not have, fetches what is missing
        once per file, and re-reads the disk afterwards instead of believing the download's
        return value. This method's job is smaller than it looks — resolve the credential, ask
        the hub once whether it is accepted, run the gate on a worker thread, and put the
        verdict where the operator already looks for it.
        """

        if getattr(self, "_downloading_all", False):
            return False
        token = getattr(self, "_weights_token", None)
        if not token:
            try:
                token, _source = hf_token.find_token()
            except Exception:                                    # noqa: BLE001
                token = None
        if not token:
            self._say("[!] a Hugging Face *read* token is needed to download the models — "
                      "paste it under Access and press Use token")
            return False
        from ..core.config import KNOWN_MODELS

        cfg = self._config
        store = ModelStore(cfg.paths.models_dir, offline=cfg.paths.offline)
        variants = list(KNOWN_MODELS)
        local = weights_gate.resolve_local_dir(str(cfg.paths.weights_local or ""))
        self._downloading_all = True
        self.panel.set_download_all_busy(True)
        self._say(f"downloading every missing model ({len(variants)} detection variant(s) and the "
                  f"OCR snapshot) — whatever is already on disk is kept")

        def work() -> None:
            try:
                # One request decides whether this is worth starting: a token the hub refuses
                # would otherwise produce a 401 per file, each looking like a separate fault.
                probe = weights_gate.verify_token(token)
                if not probe.get("ok"):
                    report: object = weights_gate.Report(
                        variants=tuple(variants), repo_id=weights_gate.REPO_ID,
                        token=token, token_source="argument",
                        offline=bool(cfg.paths.offline))
                    report.denied.append(weights_gate.REPO_ID)
                else:
                    report = weights_gate.ensure_weights(
                        variants, store=store,
                        offline=True if cfg.paths.offline else None,
                        fetch=not cfg.paths.offline, token=token,
                        finish_partial=True, with_ocr=True, fetch_ocr=True,
                        local_dir=local)
            except Exception as exc:                              # noqa: BLE001
                report = exc
            self.weights_check_ready.emit(report)

        threading.Thread(target=work, name="download-all-models", daemon=True).start()
        return True

    # -- where the weights are kept (P13.3) ----------------------------------

    def describe_weights_destination(self) -> str:
        """One line on the folder in force, for the line under the switch."""

        dest = weights_gate.resolve_local_dir(self._config.paths.weights_local)
        if dest is None:
            return (f"weights are fetched into the Hugging Face cache "
                    f"({weights_gate.hf_cache.cache_root(self._config.paths.hf_cache_dir)}); "
                    "switch to a folder to keep them somewhere you can see")
        have = 0
        try:
            have = sum(1 for p in dest.rglob("model.onnx") if p.is_file())
        except OSError:
            have = 0
        return (f"weights are kept in {dest} \u2014 {have} variant(s) there; "
                "new downloads land there too")

    def refresh_weights_destination(self) -> None:
        """Keep the line under the switch in step with the config (P13.3)."""

        self.panel.set_weights_destination(self._config.paths.weights_local)
        self.panel.set_weights_destination_state(self.describe_weights_destination())

    def apply_weights_destination(self, folder: str) -> bool:
        """Move the destination of future fetches: the hub cache, or one plain folder (P13.3).

        This is the switch the operator asked for, and its one job is to decide where the *next*
        bytes are written. Nothing already downloaded moves, because a silently rearranged cache
        is the failure this whole round was written to avoid (D112); copying what is already
        there is the separate, explicit button underneath.

        The value goes into the live config — where the gate, `--verify-weights` and the MCP
        doors all read it — and is reported as not yet written to a file, because this app
        persists a config when Export is pressed and not before.
        """

        dest = weights_gate.resolve_local_dir(folder)
        key = "" if dest is None else str(dest)
        if key == str(self._config.paths.weights_local or "").strip():
            where = key or str(weights_gate.hf_cache.cache_root(self._config.paths.hf_cache_dir))
            self._say(f"weights already go to {where}")
            self.refresh_weights_destination()
            return True
        if dest is not None:
            try:
                dest.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                self._on_failed(StudioError(
                    ErrorCode.INVALID_CONFIG,
                    f"That folder cannot be used for weights: {exc}",
                    {"hint": "pick a directory you can write to \u2014 the folder is created "
                             "if it does not exist, so a permissions problem is fatal"}))
                self.refresh_weights_destination()
                return False

        self._config.paths.weights_local = key
        self.refresh_weights_destination()
        if dest is None:
            self._say("weights will be fetched into the Hugging Face cache \u2014 nothing that "
                      "is already in a folder was touched; press Export\u2026 to keep this")
        else:
            self._say(f"weights will be fetched into {dest} as <variant>/model.onnx \u2014 "
                      "nothing was moved from the cache; press \"Copy what is cached here\" "
                      "for that, or Export\u2026 to keep this setting")
        # The verdict on screen has to be the verdict of the new place, not of the old one.
        self.start_weights_check()
        return True

    def pick_weights_folder(self) -> str:
        """Open the directory picker (the window owns dialogs, never the panel) and fill the field."""

        start = weights_gate.resolve_local_dir(self._config.paths.weights_local)
        initial = str(start) if start else str(weights_gate.suggested_local_dir())
        chosen = QFileDialog.getExistingDirectory(self, "Where should the weights live?",
                                                  initial)
        if not chosen:
            self._say("no folder chosen \u2014 the destination is unchanged until you press "
                      "\"Use this folder\"")
            return ""
        self.panel.set_weights_local_folder(chosen)
        self._say(f"weights would be kept in {chosen} \u2014 press \"Use this folder\" to "
                  "apply it")
        return chosen

    def copy_weights_local(self, folder: str) -> bool:
        """Copy the complete weights out of the hub cache into a folder, and say every path (P13.3).

        A copy, never a move: `remove_source` is not reachable from the GUI, so the cache keeps
        its files and the user can undo the whole thing by deleting a folder they made (D112,
        D113). The work runs on a worker thread \u2014 it is tens of megabytes \u2014 and every
        file it touches is named on the way back (D114).
        """

        dest = weights_gate.resolve_local_dir(folder)
        if dest is None:
            self._say("nowhere to copy to: switch to a folder first")
            return False
        if getattr(self, "_weights_copying", False):
            return False
        self._weights_copying = True
        #: The handler names the folder the bytes went into, which is the one pressed here --
        #: not whatever `paths.weights_local` happens to say, because copying does not apply it.
        self._weights_copy_dest = dest
        cfg = self._config
        variant = str(cfg.detection.model or "").strip()
        self._say(f"copying what the cache holds into {dest}\u2026")

        def work() -> None:
            try:
                out: object = weights_gate.migrate_to_local_dir(
                    cfg.paths.hf_cache_dir, dest,
                    [variant] if variant else None, apply=True)
            except Exception as exc:                                # noqa: BLE001
                out = exc
            self.weights_copy_ready.emit(out)

        threading.Thread(target=work, name="weights-copy", daemon=True).start()
        return True

    def _on_weights_copy(self, out: object) -> None:
        """The copy finished: name every file written, then let the gate re-read the disk."""

        self._weights_copying = False
        if not isinstance(out, weights_gate.Migration):
            detail = (f"{type(out).__name__}: {out}" if isinstance(out, BaseException)
                      else str(out))
            self._say(f"[!] could not copy the weights \u2014 {detail[:180]}")
            return
        into = getattr(self, "_weights_copy_dest", None) \
            or weights_gate.resolve_local_dir(self._config.paths.weights_local)
        # The names come before the folder they landed in, because a status line has a length and
        # the folder is already on the line above it: what must survive the cut is which files.
        names = ", ".join(_weight_name(dst, into) for _src, dst in out.moved) or "nothing"
        note = f"copied {len(out.moved)} file(s) into {into}: {names}"
        if out.skipped:
            note += f" \u2014 {len(out.skipped)} left in the cache"
        self._say((note + " \u2014 the cache keeps its copies")[:500])
        self.panel.set_weights_destination_state(self.describe_weights_destination())
        self.start_weights_check()

    def _set_busy(self, busy: bool) -> None:
        self.panel.set_busy(busy)
        self.run_button.setEnabled(not busy)
        self.cancel_tool_button.setEnabled(bool(busy))
        self.browse_button.setEnabled(not busy)

    # -- result rendering ----------------------------------------------------

    def set_result(self, result: PipelineResult) -> None:
        """The single entry point for a finished run: table, canvas and JSON at once.

        P7 calls this too (an MCP `run_*` finishes here), which is why nothing else in the
        window reads `result` directly.
        """
        self._result = result
        flagged = flagged_count(result.blocks)
        summary = (f"{result.block_count} block(s) · {result.detection.model} · "
                   f"{sum(1 for b in result.blocks if b.text)} read")
        if flagged:
            # Said out loud because these are the blocks a run should not be believed on:
            # one may stop mid-sentence, the others are held inside a bigger box.
            summary += f" · {flagged} flagged"
            self.summary_label.setToolTip(self._flags_legend)
        else:
            self.summary_label.setToolTip("")
        self.summary_label.setText(summary)
        self.block_tree.clear()
        for block in result.blocks:
            shown = block.text if block.text else (
                block.error.get("code", "") if block.error else "")
            item = QTreeWidgetItem(
                self.block_tree,
                [str(block.id), f"{block.score:.2f}", shown[:120],
                 " ".join(flag_marks(block))])
            note = flag_note(block)
            if note:
                item.setToolTip(3, note)
                item.setToolTip(2, note)
        self._canvas.set_result(result, self._image)
        self._json_pane.set_result(result)

    def clear_result(self) -> None:
        self._result = None
        self.block_tree.clear()
        self._canvas.clear()
        self._json_pane.clear()
        self.summary_label.setText("no result yet")

    def clear_image(self) -> None:
        """Drop the loaded page too (the MCP `reset` door; mirrors `clear_result`)."""
        self._image = None
        self._info = None
        self._payload = ()
        self._shown_path = ""      # nothing is on screen, so no page owns a finished job
        self._claims = []
        self.image_label.clear()
        self.image_label.setMinimumSize(0, 0)
        self.caption_label.setText("no image")
        self.clear_result()
        # Generate stays enabled (as it is at startup): pressing it with no page is the
        # NO_IMAGE path the window already reports, not a dead button.

    # -- selection sync (canvas <-> table <-> JSON) --------------------------

    def _on_canvas_selection(self, block_id: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self._select_row(block_id)
            self._json_pane.focus_block(block_id)
        finally:
            self._syncing = False
        block = next((b for b in (self._result.blocks if self._result else ())
                      if b.id == block_id), None)
        if block is not None:
            marks = flag_marks(block)
            self._say(f"Block #{block.id} · {block.score:.2f} · "
                      f"{block.text or (block.error or {}).get('code', 'no text')}"
                      + (f"  [{' '.join(marks)}]" if marks else ""))

    def selected_block_ids(self) -> list[int]:
        """The ids of the selected rows, sorted and de-duplicated (empty when none apply)."""
        ids: list[int] = []
        for item in self.block_tree.selectedItems():
            try:
                ids.append(int(item.text(0)))
            except ValueError:                    # a header or a hand-added row
                continue
        return sorted(set(ids))

    def _block_menu(self, pos) -> None:
        """The block table's context menu: read the selection again (P9.3).

        Nothing else lives here. A menu that offered "delete block" or "merge boxes" would make
        the window the author of its own result document, and the app's rule is that it reports
        what the engines said (D58/D60). Re-reading is the one action that stays inside that rule:
        same box, same engine, another look.
        """
        ids = self.selected_block_ids()
        if not ids or self.current_result is None:
            return
        menu = QMenu(self)
        action = menu.addAction("Re-read this block" if len(ids) == 1
                                else f"Re-read {len(ids)} blocks")
        action.setToolTip("Crop the box and run OCR again; the detector is not asked twice.\n"
                          "If the text was cut off, raise OCR › Max new tokens first.")
        if menu.exec(self.block_tree.viewport().mapToGlobal(pos)) is action:
            self.reocr_selected()

    def reocr_selected(self) -> bool:
        """Re-read the selected blocks of the shown result (P9.3).

        The same payload the page came from is handed back to the job, so a pasted image, a
        dropped file and a clipboard import all re-read exactly the pixels that were read before.
        """
        ids = self.selected_block_ids()
        result = self.current_result
        if not ids or result is None:
            return False
        kind = self._payload[0] if self._payload else "pil"   # a re-read belongs to the page
        if kind == "path":
            return self._submit(self._bridge.start_reocr_file(self._payload[1], result, ids))
        from ..core.imaging import to_png_bytes
        if kind == "bytes":
            return self._submit(self._bridge.start_reocr_bytes(
                self._payload[1], result, ids, file_name=self._payload[2],
                source="clipboard"))
        return self._submit(self._bridge.start_reocr_bytes(
            to_png_bytes(self._image), result, ids, file_name=None, source="clipboard"))

    def _on_table_selection(self) -> None:
        if self._syncing:
            return
        items = self.block_tree.selectedItems()
        if not items:
            return
        try:
            block_id = int(items[0].text(0))
        except ValueError:                        # a header or a hand-added row
            return
        self._syncing = True
        try:
            self._canvas.select_block(block_id)
            self._json_pane.focus_block(block_id)
        finally:
            self._syncing = False

    def _select_row(self, block_id: int) -> None:
        for row in range(self.block_tree.topLevelItemCount()):
            item = self.block_tree.topLevelItem(row)
            if item is not None and item.text(0) == str(block_id):
                self.block_tree.setCurrentItem(item)
                return

    # -- view settings -------------------------------------------------------

    def set_config(self, config: AppConfig) -> None:
        """The single door a *config* enters the window by (P7; mirrors `set_result()`).

        `import_config()` and the MCP `set_config` / `import_config` tools both end here, so
        the window's own object, the widgets and the canvas can never disagree — and a later
        Generate (which rebuilds the pipeline from `collect_into(self._config)`) runs what the
        MCP client asked for, not what the window remembered.
        """
        self._config = config
        self.panel.set_models(self._startup_catalog(), offline=bool(config.paths.offline))
        self.panel.apply_config(config)
        self._apply_view_settings()

    def apply_view_config(self) -> None:
        """Public door for "the `gui.*` section moved, redraw the canvas" (P7)."""
        self._apply_view_settings()

    def _apply_view_settings(self) -> None:
        """Push the panel's `gui.*` widgets into the canvas (it is the only consumer)."""
        gui = self.panel.collect_into(self._config).gui
        self._canvas.set_overlay_visible(gui.overlay_visible)
        self._canvas.set_labels_visible(gui.labels_visible)
        self._canvas.set_fill_opacity(gui.fill_opacity)
        self._canvas.set_hover_opacity(gui.hover_opacity)
        self._canvas.set_zoom(mode=gui.zoom_mode, percent=gui.zoom_percent)

    # -- config -------------------------------------------------------------

    def _export_button_pressed(self) -> None:
        """Toolbar slot — see `_build_toolbar`: never let `clicked`'s bool become `path`."""
        self.export_config()

    def _import_button_pressed(self) -> None:
        self.import_config()

    def export_config(self, path: Optional[Union[str, Path]] = None) -> Optional[str]:
        target = path
        if target is None:
            target, _ = QFileDialog.getSaveFileName(self, "Export configuration",
                                                    "animetext.config.json",
                                                    "JSON (*.json)")
            if not target:
                return None
        try:
            written = save_config_file(self.panel.collect_into(self._config), target)
        except StudioError as exc:
            self._on_failed(exc)
            return None
        self._say(f"Configuration written to {written}")
        return str(written)

    def import_config(self, path: Optional[Union[str, Path]] = None) -> bool:
        source = path
        if source is None:
            source, _ = QFileDialog.getOpenFileName(self, "Import configuration", ".",
                                                    "JSON (*.json)")
            if not source:
                return False
        try:
            config = load_config_file(source)
        except StudioError as exc:
            self._on_failed(exc)
            return False
        before = self._config.to_dict()
        self.set_config(config)
        # P8.8: some keys are read once, at server start. The file's value is kept (an export
        # stays faithful), but the badge on the panel still describes the server that is
        # actually listening — so say so here instead of letting the two disagree in silence.
        waiting = restart_required(changed_config_keys(before, config.to_dict()))
        if waiting:
            self._say(f"Configuration imported from {source} — "
                      f"{', '.join(waiting)} take effect next start: the MCP server is still "
                      f"running with the settings it bound with")
        else:
            self._say(f"Configuration imported from {source}")
        return True

    # -- odds and ends ------------------------------------------------------

    def _say(self, message: str) -> None:
        self.status_label.setText(message)

    def set_closing_hook(self, hook) -> None:                       # P7 (the MCP service)
        """Register a callable to run first thing on close (closes the Qt bridge)."""
        self._closing_hook = hook

    def _remember_settings(self) -> None:
        """Write what the panel currently says, for the next time the window opens (P16).

        The panel's answers, not `self._config`: the panel is what the operator last touched,
        and it is the same `collect_into` a run uses, so what is remembered is what a run would
        have done. Nothing is written for the mock window (`--gui-smoke`, the test suite) and
        nothing is ever written by a door that has no operator.
        """

        if self._mock or getattr(self, "_settings_written", False):
            return
        from ..core.settings import save_settings

        try:
            written = save_settings(self.panel.collect_into(self._config))
        except Exception:                                   # noqa: BLE001 - closing regardless
            return
        self._settings_written = written is not None

    def closeEvent(self, event) -> None:                          # noqa: N802 (Qt API)
        hook = getattr(self, "_closing_hook", None)
        if hook is not None:
            try:
                hook()
            except Exception:                                       # noqa: BLE001
                pass    # a dead bridge must not keep the window open
        self._remember_settings()
        self._bridge.shutdown()
        if self._manager.is_busy:
            self._manager.cancel()
            self._manager.wait(2.0)
        super().closeEvent(event)

    # -- the MCP endpoint: copy it, or move it (P10.2) -----------------------

    def copy_mcp_endpoint(self, text: str) -> None:
        """Put the endpoint on the clipboard — the line exists so it can be pasted elsewhere."""
        from PySide6.QtGui import QGuiApplication

        QGuiApplication.clipboard().setText(text or "")
        self._say(f"Copied {text}" if text else "Nothing to copy: the MCP server is not running")

    def apply_mcp_bind(self, host: str, port: int) -> bool:
        """Move the running MCP server to a new bind, without restarting the app (P10.2).

        Binding is done once, by the operating system, when the server starts — so "apply" here
        means stop and start again, and a harness that was connected is dropped. That is the
        honest reading of a Rebind button. What is *not* honest would be leaving the panel
        showing an address that nothing listens on: if the new bind fails, the previous one is
        put back and said out loud, and the config keeps the address that is actually serving.
        """
        from ..core.bind import is_bind_host

        host, port = str(host).strip(), int(port)
        if not is_bind_host(host):
            self._on_failed(StudioError(
                ErrorCode.INVALID_ARGUMENT,
                f"{host!r} is not an address to bind to.",
                {"hint": "a dotted IPv4 (192.168.1.20), an IPv6 literal in brackets ([::1]), "
                         "or a host name — no port and no http:// prefix",
                 "port": port}))
            return False

        service, server = getattr(self, "mcp_service", None), getattr(self, "mcp_server", None)
        current = self._config.mcp
        if service is None or server is None or current.transport != "streamable-http":
            # Nothing to move (transport none/stdio, or a window built without a server):
            # remember the address so the next start uses it, and say that is what happened.
            self._config.mcp.host, self._config.mcp.port = host, port
            self.panel.set_mcp_bind(host, port)
            self._say(f"MCP bind set to {host}:{port} for the next start — "
                      f"transport is {current.transport!r}, so nothing is listening now")
            return True
        if (current.host, current.port) == (host, port) and server.running:
            self.panel.refresh_bind_hint()
            self._say(f"MCP is already bound to {host}:{port}")
            return True

        from .app import start_mcp

        previous = (current.host, current.port, current.auth_token)
        candidate = self.panel.collect_into(self._config)
        candidate.mcp.host, candidate.mcp.port = host, port
        server.stop()
        new_server, info = start_mcp(service, candidate, window=self)
        if info.get("running"):
            self.mcp_server = new_server
            self._config = candidate
            self.panel.set_mcp_bind(host, port)
            self._say(f"MCP server rebound to {info['url']} — reconnect your harness")
            return True

        # The bind failed. Put back what was working before anything else is said.
        fallback = self.panel.collect_into(self._config)
        fallback.mcp.host, fallback.mcp.port = previous[0], previous[1]
        old_server, old_info = start_mcp(service, fallback, window=self)
        self.mcp_server = old_server if old_info.get("running") else new_server
        if old_info.get("running"):
            self._config = fallback
            self.panel.set_mcp_bind(previous[0], previous[1])
        failure = info.get("error") or {}
        self._say(f"MCP could not bind {host}:{port} — "
                  f"{failure.get('message', 'the address was refused')}; "
                  f"still on {old_info.get('url') or previous[0]}:{previous[1]}")
        return False

    def apply_mcp_profile(self, profile: str) -> bool:
        """Rebuild the running MCP server offering a different set of tools (P14).

        The toolset is read once, when the server object is built, so "apply" is another
        stop/start - the same honest mechanics as a rebind. A session already connected keeps the
        list it was handed until it reconnects, which is what gets said: implying every client
        just changed would be a lie about somebody else's socket.
        """
        from ..core.config import MCP_PROFILES

        profile = str(profile or "").strip().lower()
        if profile not in MCP_PROFILES:
            self._on_failed(StudioError(
                ErrorCode.INVALID_ARGUMENT, f"Unknown MCP toolset {profile!r}.",
                {"known": sorted(MCP_PROFILES),
                 "hint": "\"simple\" withholds the operator-only tools; \"full\" is all of them"}))
            return False

        service, server = getattr(self, "mcp_service", None), getattr(self, "mcp_server", None)
        if service is None or server is None or not server.running:
            self._config.mcp.profile = profile
            self.panel.set_mcp_profile(profile)
            self._say(f"MCP toolset set to {profile} for the next start — nothing is listening now")
            return True
        if self._config.mcp.profile == profile:
            self._say(f"MCP already offers the {profile} toolset — a connected harness must "
                      f"reconnect to see it")
            return True

        from .app import start_mcp

        previous = self._config.mcp.profile
        candidate = self.panel.collect_into(self._config)
        candidate.mcp.profile = profile
        server.stop()
        new_server, info = start_mcp(service, candidate, window=self)
        if info.get("running"):
            self.mcp_server = new_server
            self._config = candidate
            self._say(f"MCP toolset is now {profile} — reconnect your harness for the new "
                      f"tool list ({info.get('url') or ''})")
            return True

        failure = info.get("error") or {}
        fallback = self.panel.collect_into(self._config)
        fallback.mcp.profile = previous
        old_server, old_info = start_mcp(service, fallback, window=self)
        self.mcp_server = old_server if old_info.get("running") else new_server
        if old_info.get("running"):
            self.panel.set_mcp_profile(previous)
        self._say(f"MCP could not switch to the {profile} toolset — "
                  f"{failure.get('message', 'the server did not come back')}; still on {previous}")
        return False

    # -- the Hugging Face token (P10.3) -------------------------------------

    def apply_hf_token(self, token: str) -> bool:
        """Hand a typed-in token to the engines. It never enters the config document (D11).

        The engines read it the next time they need the Hub — a download, a variant listing, a
        model load. A model already in memory keeps the session it has; saying so is better than
        pretending the token took effect on a model that is already running.
        """
        token = str(token or "").strip()

        # A credential from another website is not worth handing to an engine: the engine would
        # hold it, report it as set, and be refused on every use — which is how a GitHub token
        # arrives looking like a broken app. The panel shows the same sentence under the field the
        # moment it is typed; this is the door, not the notice (D106).
        shape = describe_hf_token(token)
        if not shape["usable"]:
            self._say(f"[!] {shape['message']}")
            return False

        targets = [self._manager.detection, self._manager.ocr]
        applied, loaded = 0, 0
        for engine in targets:
            setter = getattr(engine, "set_hf_token", None)
            if not callable(setter):
                continue
            try:
                if setter(token or None):
                    applied += 1
                    if bool(getattr(engine, "is_loaded", False)):
                        loaded += 1
            except Exception:                                       # noqa: BLE001
                continue                                            # a fake that refuses, fine
        if not applied:
            self._on_failed(StudioError(ErrorCode.INVALID_ARGUMENT,
                                        "These engines take no Hugging Face token."))
            return False
        if token:
            self.panel.set_hf_token_state(f"token in memory ({len(token)} characters)")
            self._say((f"[!] {shape['message']} " if shape["message"] else "")
                      + f"HF token set on {applied} engine(s) — used for the next download or load"
                      + (f"; {loaded} model(s) already in memory keep their session" if loaded
                         else ""))
        else:
            self.panel.set_hf_token_state("no token in the app")
            self._say("HF token cleared from the app — falling back to $HF_TOKEN or a token file")
        # The panel's token is the same consent for the gate's download button, whichever way
        # it arrived (typing + Use token, or a direct call from a test). (P18)
        self._weights_token = str(token or "").strip() or None
        self._refresh_download_all()
        return True

    def describe_hf_token(self) -> str:
        """Where the token in force came from — the source and its length, never the value."""
        from ..core.model_store import discover_token_file, read_token_file

        for engine in (self._manager.detection, self._manager.ocr):
            getter = getattr(engine, "hf_token", None)
            if getter:
                return f"in use ({len(str(getter))} characters)"
        import os

        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            if (os.environ.get(name) or "").strip():
                return f"from ${name}"
        found = discover_token_file()
        if found is not None and read_token_file(found):
            return f"from {found.name}"
        return "none — only needed for the gated detection repo"

    # -- the dataset browser and its queue (P10.4) --------------------------

    def _build_dataset_dock(self) -> None:
        from .dataset import DatasetDock

        dock = DatasetDock(self, store=getattr(self, "_results", None))
        dock.display_requested.connect(self.show_dataset_entry)
        dock.save_all_requested.connect(self.save_all_results)
        dock.queue_requested.connect(self.queue_paths)
        dock.stop_requested.connect(self.stop_queue)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        # Visible from the start (P10.4): a browser that has to be discovered is not a browser.
        # `Files…` hides it again, and a dock the user closed stays closed for the session.
        dock.setVisible(True)
        self._dataset_dock = dock

    @property
    def dataset_dock(self):
        return self._dataset_dock

    def open_dataset_folder(self, path=None) -> bool:
        """Browse for (or hand over) a folder of images and list it (P10.4)."""
        from .dataset import list_images

        if path is None:
            start = self._config.paths.last_image_dir or str(Path.cwd())
            path = QFileDialog.getExistingDirectory(self, "Open a folder of images", start)
        if not path:
            return False
        found = list_images(path)
        self._dataset_dock.set_start_folder(path)
        self._dataset_dock.set_entries(path, found)
        self._dataset_dock.setVisible(True)
        self._say(f"{len(found)} image(s) in {path}"
                  + (" — click a name to show it, select some to process" if found
                     else " — no readable image names here"))
        return True

    def show_dataset_entry(self, path: str) -> bool:
        """Display one file from the browser. Refused while a job owns the page."""
        if self._manager.is_busy:
            self._say("a job is running — Cancel first, or queue the file instead")
            return False
        return self.load_path(path)

    def queue_paths(self, paths: list) -> int:
        """Queue files to run one after another. The queue is the window's, not the MCP's.

        The single-flight rule (D43) still owns the machine: one job at a time, and an MCP
        request that arrives mid-batch is answered `BUSY` exactly as it is for a second human
        click — the documented contract, unchanged, because a harness branches on that code and a
        silently queued tool call is a tool call that answers late. What the queue adds is
        patience on *this* side: when the slot is held by someone else, the next page waits for
        the next free moment instead of giving up, so a harness can take the engine between pages
        and the batch picks up afterwards.
        """
        fresh = [str(p) for p in paths if str(p)]
        if not fresh:
            return 0
        self._queue.extend(fresh)
        self._queue_total += len(fresh)
        self._queue_open = True
        if self._dataset_dock is not None:
            self._dataset_dock.setVisible(True)
        self._say_queue(f"queued {len(self._queue)} page(s)")
        self._pump_queue()
        return len(fresh)

    def stop_queue(self) -> int:
        """Drop what has not started. A running page is left alone — Cancel stops that."""
        dropped, self._queue = len(self._queue), []
        self._queue_open = False
        self._refresh_queue_line()
        self._say(f"queue stopped — {dropped} page(s) dropped" if dropped else "queue is empty")
        return dropped

    def _pump_queue(self) -> None:
        """Start the next queued page if — and only if — the machine is free."""
        if self._queue_pumping:
            return                      # a failure inside the loop already loops
        if not self._queue or self._manager.is_busy:
            return                      # busy: the next job-finished signal pumps again
        self._queue_pumping = True
        try:
            while self._queue and not self._manager.is_busy:
                path = self._queue.pop(0)
                self._queue_current = path
                if self._dataset_dock is not None:
                    self._dataset_dock.set_queue_state(
                        len(self._queue), self._queue_total, done=self._queue_done,
                        running=Path(path).name, failed=self._queue_failed)
                if not self.load_path(path):
                    # `load_path` has already reported it, and that report ran the settle path;
                    # count the miss and take the next file rather than unwinding a stack.
                    self._note_queued_result(path, ok=False)
                    continue
                self.run_now()
                return
        finally:
            self._queue_pumping = False
        self._refresh_queue_line()

    def _note_queued_result(self, path: str, *, ok: bool) -> None:
        """One queued page settled: tick it in the list and count it.

        Counted here and not derived from "queued minus pending", because pending goes to zero the
        moment the last page *starts*: the tally a user reads has to answer "how many came back",
        which is only known when the job finishes.
        """
        if not self._queue_current or str(path) != self._queue_current:
            return                      # nothing of ours is in flight: an MCP run, or a failed
                                        # config import — neither is a page that came back bad
        self._queue_current = ""
        if ok:
            self._queue_done += 1
        else:
            self._queue_failed += 1
        if self._dataset_dock is not None:
            self._dataset_dock.mark_result(path, ok)

    def _queue_settled(self, *, ok: bool = True) -> None:
        """Called after any job settles: finished, failed, or cancelled.

        Failure is not the end of a batch: one unreadable page must not cost the other forty.
        Cancellation is — the button that stops the run is the button that stops the batch.
        """
        from PySide6.QtCore import QTimer

        self._note_queued_result(self._queue_current, ok=ok)
        if self._queue:
            # Deferred one turn on purpose. The worker still holds the slot while its own
            # `finished` signal is being delivered, so a pump from in here would read
            # `is_busy`, give up, and leave the batch stopped with pages still queued.
            self._say_queue(f"{self._queue_done} of {self._queue_total} page(s) done")
            QTimer.singleShot(0, self._pump_queue)
        elif self._queue_open and not self._queue_current:
            self._queue_open = False
            self._refresh_queue_line()
            self._say_queue(f"batch finished — {self._queue_done} read"
                            + (f", {self._queue_failed} failed" if self._queue_failed else ""))
        else:
            self._refresh_queue_line()

    def _refresh_queue_line(self) -> None:
        if self._dataset_dock is not None:
            self._dataset_dock.set_queue_state(len(self._queue), self._queue_total,
                                               done=self._queue_done,
                                               failed=self._queue_failed)

    def _say_queue(self, message: str) -> None:
        """Status line, with the batch tally appended while a batch is in progress."""
        self._refresh_queue_line()
        tally = ""
        if self._queue_total:
            tally = f"  [batch {self._queue_done}/{self._queue_total}"
            tally += f", {self._queue_failed} failed]" if self._queue_failed else "]"
        self._say(message + tally)
