"""The left control panel: every knob the pipeline takes, plus the run buttons.

Built so the window can be constructed and driven headlessly: no dialogs are opened from
inside a widget (Export/Import *emit* a request and the window decides), every value is a
real widget with a bounded range, and `apply_config()` / `collect_into()` are the only ways
state crosses the boundary — so a test can set the whole panel without touching pixels.
"""
from __future__ import annotations

import re
from html import escape
from typing import Any, Iterable, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QRadioButton, QSlider, QSpinBox, QVBoxLayout, QWidget,
    QSizePolicy,
)

from ..core.bind import BIND_SUGGESTIONS, is_bind_host
from ..core.config import AppConfig, MODEL_PRESETS
from ..core.model_store import HF_TOKEN_URL, describe_hf_token
from ..core.pipeline import order_detections  # noqa: F401  (documents the modes live here)

#: kept in sync with `config.GuiConfig.zoom_percent` bounds (validated there too)
ZOOM_MIN_PERCENT = 10
ZOOM_MAX_PERCENT = 800

READING_ORDERS = ("manga_rtl", "top_to_bottom", "score")
READING_ORDER_LABELS = {
    "manga_rtl": "Manga (right→left)",
    "top_to_bottom": "Top→bottom, left→right",
    "score": "Most confident first",
}
DEVICES = ("auto", "cpu", "cuda", "cuda:0", "cuda:1")
#: The budgets the vendored processor implements; "auto" routes between them per crop.
#: 512 was missing until P8.2b — see `core.config.MAX_PATCHES_CHOICES`.
PATCH_BUDGETS = ("auto", "128", "192", "256", "384", "512")


def _link(slider: QSlider, spin: QDoubleSpinBox) -> None:
    """Keep a 0–100 slider and a 0.00–1.00 spin box in step (single source: the spin)."""
    slider.setValue(int(round(spin.value() * 100)))

    def from_slider(value: int) -> None:
        spin.setValue(value / 100.0)

    def from_spin(value: float) -> None:
        if int(round(value * 100)) != slider.value():
            slider.setValue(int(round(value * 100)))

    slider.valueChanged.connect(from_slider)
    spin.valueChanged.connect(from_spin)


class ControlPanel(QWidget):
    """Model + thresholds + OCR group + reading order + run controls."""

    generate_requested = Signal()
    cancel_requested = Signal()
    export_requested = Signal()
    import_requested = Signal()
    model_changed = Signal(str)
    #: any `gui.*` widget moved — the window pushes the new view settings to the canvas
    view_changed = Signal()
    #: P10.2: the endpoint line was clicked with Copy — carries the text to put on the clipboard
    mcp_copy_requested = Signal(str)
    #: P10.2: "Rebind" was pressed — the window moves the running server to (host, port)
    mcp_bind_requested = Signal(str, int)
    #: Which tools a session is offered ("full" / "simple"). Applied by restarting the server.
    mcp_profile_requested = Signal(str)
    #: P10.3: an HF token was typed in — the window hands it to the engines, never to the config
    hf_token_requested = Signal(str)
    #: A click on the one action the weights hint offers (P13.1): "finish", "retry", …
    weights_action_requested = Signal(str)
    #: P13.3: where the weights are to be kept — a folder, or "" for the Hugging Face cache
    weights_destination_requested = Signal(str)
    #: P13.3: "copy what is already cached here", the one case where files may be moved
    weights_copy_requested = Signal(str)
    #: P18: fetch every detection variant and the OCR snapshot in one gesture. The window owns
    #: the thread; the panel only reports whether a token is available and whether work runs.
    download_all_requested = Signal()
    #: P13.3: the folder field wants a directory picker, which is the window's job, not ours
    weights_browse_requested = Signal()

    def __init__(self, config: Optional[AppConfig] = None, parent: Optional[QWidget] = None,
                 *, mock: bool = False) -> None:
        super().__init__(parent)
        self._mock = mock
        self._catalog: list[dict[str, Any]] = []
        self._programmatic = False          # suppress model_changed while applying a config

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.addWidget(self._badges())
        layout.addWidget(self._server_group())
        layout.addWidget(self._access_group())
        layout.addWidget(self._detection_group())
        layout.addWidget(self._ocr_group())
        layout.addWidget(self._order_group())
        layout.addWidget(self._view_group())
        layout.addWidget(self._results_group())
        layout.addWidget(self._run_group())
        layout.addWidget(self._config_group())
        layout.addStretch(1)
        self.apply_config(config or AppConfig.default())

    # -- building blocks ----------------------------------------------------

    def _badges(self) -> QWidget:
        """Two rows, not one: the short state badges, then the MCP endpoint on a row of its own.

        P10.1 found the reason by looking at a real window: five labels in one QHBoxLayout inside
        a 380 px column, so the one line a user actually needs to read — the address a harness
        dials — was given ~100 px of the ~215 px its text needs, and arrived cut in half. The
        short badges can be squeezed and still say their piece; a URL cannot, so it got the row.
        It is also selectable and has a Copy button, because the whole point of the line is to
        paste it somewhere else.
        """
        box = QWidget(self)
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(2)

        self.mock_badge = QLabel("MOCK ENGINES" if self._mock else "REAL ENGINES", box)
        self.offline_badge = QLabel("", box)
        #: P8: engine state must be visible — `unload_engines` used to leave no trace on
        #: screen but a log row. `MainWindow.refresh_engine_badge()` owns the wording.
        self.engines_badge = QLabel("engines: —", box)
        #: P9.2: "models: presets" when the variant list came from the bundle + compiled presets
        #: rather than the repo. Empty otherwise, so it is never noise — it only appears when the
        #: list is a fallback, which is exactly when a user picks a model and should know.
        self.models_badge = QLabel("", box)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        for badge in (self.mock_badge, self.offline_badge, self.engines_badge,
                      self.models_badge):
            badge.setObjectName("badge")
            row.addWidget(badge)
        row.addStretch(1)
        grid.addLayout(row, 0, 0, 1, 2)

        #: P7 flips this to "MCP: http://…"; until then it states the truth (not started).
        self.mcp_badge = QLabel("MCP: off", box)
        self.mcp_badge.setObjectName("badge")
        self.mcp_badge.setWordWrap(True)      # wrap rather than clip: a half a URL is no use
        self.mcp_badge.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse
                                               | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        self.mcp_badge.setSizePolicy(QSizePolicy.Policy.Expanding,
                                     QSizePolicy.Policy.Preferred)
        self.mcp_copy_button = QPushButton("Copy", box)
        self.mcp_copy_button.setToolTip("Copy the MCP endpoint to the clipboard — it is what a "
                                        "harness needs to connect")
        self.mcp_copy_button.setEnabled(False)
        self.mcp_copy_button.clicked.connect(self._copy_mcp_endpoint)
        grid.addWidget(self.mcp_badge, 1, 0)
        grid.addWidget(self.mcp_copy_button, 1, 1, Qt.AlignmentFlag.AlignRight)
        self._mcp_endpoint = ""
        return box

    def set_mcp_status(self, text: str) -> None:
        """Called by the MCP server (P7) when it starts/stops/rebinds.

        The endpoint is pulled out of the text as it goes by, so every existing caller keeps
        working and the Copy button always has the live address — the one that answers, not the
        one a field is about to ask for.
        """
        text = (text or "MCP: off").strip()
        self.mcp_badge.setText(text)
        found = re.search(r"https?://[^\s]+", text)
        self._mcp_endpoint = found.group(0).rstrip(",;.)") if found else ""
        self.mcp_copy_button.setEnabled(bool(self._mcp_endpoint))
        self.refresh_bind_hint()

    def mcp_endpoint(self) -> str:
        """The address the running server answers on ("" when there is none)."""
        return self._mcp_endpoint

    def _copy_mcp_endpoint(self) -> None:
        self.mcp_copy_requested.emit(self.mcp_endpoint() or self.mcp_badge.text())

    def set_engine_status(self, text: str) -> None:
        """Show the engine state (P8). Empty text restores the neutral placeholder."""
        self.engines_badge.setText(text or "engines: —")

    def set_model_list_status(self, text: str, detail: str = "") -> None:
        """Show "models: presets" while the repo listing did not answer (P9.2).

        Empty ``text`` hides the badge entirely — a badge that is always there becomes scenery,
        and scenery does not carry a warning. ``detail`` (the engine's own reason) goes in the
        tooltip, where it is available to whoever wants it and invisible to whoever does not.
        """
        self.models_badge.setText(text or "")
        self.models_badge.setToolTip(detail or "")
        self.models_badge.setVisible(bool(text))

    def set_download_all_enabled(self, enabled: bool) -> None:
        """A token is what makes this button possible, so its absence is what greys it out.

        Deliberately not a validity probe on every keystroke: the click itself asks the hub once
        (`verify_token`) and reports a refusal, which costs one request instead of one per
        character and keeps the UI from stalling on the network.
        """
        self._download_all_token = bool(enabled)
        self.download_all_button.setEnabled(self._download_all_token
                                            and not self._download_all_busy)

    def set_download_all_busy(self, busy: bool) -> None:
        self._download_all_busy = bool(busy)
        self.download_all_button.setText("Downloading\u2026" if busy
                                         else "Download all models from HF")
        self.download_all_button.setEnabled(self._download_all_token and not busy)

    def _detection_group(self) -> QWidget:
        box = QGroupBox("Detection", self)
        form = QFormLayout(box)

        # P18: the one gesture a non-specialist needs. It fetches what is missing, verifies what
        # lands, and leaves everything already on disk alone — the gate does the work; this
        # button only asks for it. Greyed out without a token because detection is gated.
        self.download_all_button = QPushButton("Download all models from HF", box)
        self.download_all_button.setToolTip(
            "Fetch every detection variant and the OCR snapshot this machine does not have,\n"
            "verify each file on disk, and keep anything already here. Needs a Hugging Face\n"
            "read token for the gated detection repo; the OCR repo is public.")
        self._download_all_token = False
        self._download_all_busy = False
        self.download_all_button.setEnabled(False)
        self.download_all_button.clicked.connect(self.download_all_requested)
        form.addRow(self.download_all_button)

        self.model_combo = QComboBox(box)
        self.model_combo.currentTextChanged.connect(self._on_model_text)
        form.addRow("Model", self.model_combo)

        # Where the weights actually live. A fresh clone has none in the project, so the app reads
        # them from the Hugging Face cache instead — and nothing on screen said so. Someone who
        # went looking for "the models folder" found an empty directory, an app that worked, and
        # no way to reconcile the two.
        self.weights_hint = QLabel("", box)
        self.weights_hint.setObjectName("hint")
        self.weights_hint.setWordWrap(True)
        self.weights_hint.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # Only a hint with an action attached is rich text, so only then does it accept a click;
        # `set_weights_hint` flips the flags. The signal goes to the window, which owns the thread.
        self.weights_hint.linkActivated.connect(self.weights_action_requested.emit)
        form.addRow("", self.weights_hint)
        form.addRow(self._weights_destination_row(box))

        self.iou_spin = QDoubleSpinBox(box)
        self.iou_spin.setRange(0.0, 1.0)
        self.iou_spin.setSingleStep(0.01)
        self.iou_spin.setDecimals(2)
        self.iou_slider = QSlider(Qt.Orientation.Horizontal, box)
        self.iou_slider.setRange(0, 100)
        iou_row = QHBoxLayout()
        iou_row.addWidget(self.iou_slider, 1)
        iou_row.addWidget(self.iou_spin)
        _link(self.iou_slider, self.iou_spin)
        form.addRow("IoU", iou_row)

        self.score_spin = QDoubleSpinBox(box)
        self.score_spin.setRange(0.0, 1.0)
        self.score_spin.setSingleStep(0.01)
        self.score_spin.setDecimals(2)
        self.score_slider = QSlider(Qt.Orientation.Horizontal, box)
        self.score_slider.setRange(0, 100)
        score_row = QHBoxLayout()
        score_row.addWidget(self.score_slider, 1)
        score_row.addWidget(self.score_spin)
        _link(self.score_slider, self.score_spin)
        self.recommended_button = QPushButton("Recommended", box)
        self.recommended_button.setToolTip("Use the threshold the model was shipped with")
        self.recommended_button.clicked.connect(self._use_recommended_threshold)
        score_row.addWidget(self.recommended_button)
        form.addRow("Score", score_row)
        return box

    # -- where the weights live (P13.3) ------------------------------------
    #
    # The hub cache is the right default and the wrong home for a 100 MB file somebody wants
    # next to their scans — and it is the place where a stopped download can hide behind its own
    # metadata. `paths.weights_local` already meant "a plain folder instead", but it could only
    # be set by editing JSON, which is not a switch. Two radio buttons and a field are.
    #
    # Applying is a button, not a keystroke, for the same reason Rebind is: the folder decides
    # where the next bytes go, and a half-typed path in a field must never become that answer.

    def _weights_destination_row(self, parent: QWidget) -> QWidget:
        wrap = QWidget(parent)
        form = QFormLayout(wrap)
        form.setContentsMargins(0, 0, 0, 0)

        self.weights_cache_radio = QRadioButton("Hugging Face cache", wrap)
        self.weights_local_radio = QRadioButton("a folder of mine", wrap)
        self.weights_cache_radio.setToolTip(
            "The default: weights are fetched into the hub cache (~/.cache/huggingface/hub, "
            "or $HF_HUB_CACHE) as blobs behind symlinks. Shared with every other app on this "
            "machine, and the layout whose metadata can outlive a failed download.")
        self.weights_local_radio.setToolTip(
            "Fetch into one plain folder instead, as <folder>/<variant>/model.onnx — a real "
            "file at full size, no blobs, no symlinks, nothing to go stale. Chosen folder is "
            "created on demand. Nothing already downloaded is moved unless you press "
            "\"Copy what is cached here\" below.")
        radios = QHBoxLayout()
        radios.setContentsMargins(0, 0, 0, 0)
        radios.addWidget(self.weights_cache_radio)
        radios.addWidget(self.weights_local_radio)
        radios.addStretch(1)
        form.addRow("Weights in", radios)

        self.weights_local_edit = QLineEdit(wrap)
        self.weights_local_edit.setClearButtonEnabled(True)
        self.weights_local_edit.setEnabled(False)
        self.weights_local_edit.setPlaceholderText(str(self._suggested_local_dir()))
        self.weights_local_edit.setToolTip(
            "Folder to keep detection weights in. Absolute, or ~/... ; a bare name is taken "
            "under the folder this app was started from.")
        self.weights_local_edit.returnPressed.connect(self._weights_destination_pressed)
        self.weights_local_browse = QPushButton("Browse…", wrap)
        self.weights_local_browse.setEnabled(False)
        self.weights_local_browse.setToolTip("Pick the folder — the window opens the picker")
        self.weights_local_browse.clicked.connect(self.weights_browse_requested)
        self.weights_local_apply = QPushButton("Use this folder", wrap)
        self.weights_local_apply.setToolTip(
            "Keep future downloads in the folder above. Existing files are not moved: press "
            "\"Copy what is cached here\" for that, and every file it touches is named.")
        self.weights_local_apply.clicked.connect(self._weights_destination_pressed)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self.weights_local_edit, 1)
        folder_row.addWidget(self.weights_local_browse)
        form.addRow("Folder", folder_row)

        self.weights_local_copy = QPushButton("Copy what is cached here", wrap)
        self.weights_local_copy.setEnabled(False)
        self.weights_local_copy.setToolTip(
            "Copy the complete weights that are already in the hub cache into the folder "
            "above. A copy, never a move: the cache keeps its files, and every path written "
            "is reported.")
        self.weights_local_copy.clicked.connect(self._weights_copy_pressed)
        form.addRow("", self.weights_local_copy)
        form.addRow("", self.weights_local_apply)

        self.weights_local_hint = QLabel("", wrap)
        self.weights_local_hint.setObjectName("hint")
        self.weights_local_hint.setWordWrap(True)
        self.weights_local_hint.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("", self.weights_local_hint)

        for radio in (self.weights_cache_radio, self.weights_local_radio):
            radio.toggled.connect(self._weights_destination_changed)
        self.weights_cache_radio.setChecked(True)
        return wrap

    @staticmethod
    def _suggested_local_dir() -> str:
        """The folder suggested when the switch is thrown: ``<launch folder>/models-local``."""

        from ..core import weights_gate

        return str(weights_gate.suggested_local_dir())

    def weights_destination_value(self) -> str:
        """What the two radios and the field say right now ("" = the Hugging Face cache)."""

        if not self.weights_local_radio.isChecked():
            return ""
        return self.weights_local_edit.text().strip()

    def set_weights_destination(self, value: str) -> None:
        """Fill the radios and the field from a config document, without applying anything."""

        text = str(value or "").strip()
        self._programmatic = True
        try:
            self.weights_local_radio.setChecked(bool(text))
            self.weights_cache_radio.setChecked(not text)
            self.weights_local_edit.setText(text)
        finally:
            self._programmatic = False
        self._weights_destination_changed()

    def set_weights_local_folder(self, path: str) -> None:
        """Put a picked directory in the field (from Browse). Filling it is not applying it."""

        text = str(path or "").strip()
        if not text:
            return
        self.weights_local_radio.setChecked(True)
        self.weights_local_edit.setText(text)
        self.weights_local_edit.setEnabled(True)
        self.weights_local_browse.setEnabled(True)
        self.weights_local_copy.setEnabled(True)
        self.weights_local_apply.setEnabled(True)

    def set_weights_destination_state(self, text: str) -> None:
        """The line under the switch: what is in force now, in the words the window chose."""

        self.weights_local_hint.setText(text or "")
        self.weights_local_hint.setVisible(bool(text))

    def _weights_destination_changed(self, *_args: object) -> None:
        local = self.weights_local_radio.isChecked()
        self.weights_local_edit.setEnabled(local)
        self.weights_local_browse.setEnabled(local)
        self.weights_local_copy.setEnabled(local)
        self.weights_local_apply.setEnabled(local)
        self.weights_local_apply.setText("Use this folder" if local else "Use the HF cache")
        if self._programmatic:
            return
        if local and not self.weights_local_edit.text().strip():
            self.weights_local_edit.setPlaceholderText(self._suggested_local_dir())

    def _weights_destination_pressed(self) -> None:
        self.weights_destination_requested.emit(self.weights_destination_value())

    def _weights_copy_pressed(self) -> None:
        self.weights_copy_requested.emit(self.weights_destination_value()
                                         or self._suggested_local_dir())

    def _ocr_group(self) -> QWidget:
        box = QGroupBox("OCR", self)
        form = QFormLayout(box)
        self.device_combo = QComboBox(box)
        self.device_combo.addItems(DEVICES)
        self.device_combo.setEditable(True)          # cuda:2 on a box with more GPUs
        form.addRow("Device", self.device_combo)

        # Room to leave on the card, because "there is a GPU" and "the GPU has room for the
        # model" are different questions (P14.2). Shown next to Device for that reason: the
        # two fields are read together, and this one is why `auto` sometimes says cpu.
        self.min_free_spin = QSpinBox(box)
        self.min_free_spin.setRange(0, 65536)
        self.min_free_spin.setSingleStep(256)
        self.min_free_spin.setSuffix(" MB")
        self.min_free_spin.setToolTip(
            "Memory that must still be free on the GPU after the model is loaded.\n"
            "auto picks the GPU only when this much is left over; an explicit cuda is\n"
            "used anyway, with the shortfall in the log. 0 always uses the GPU.")
        form.addRow("Min free VRAM", self.min_free_spin)

        self.patches_combo = QComboBox(box)
        self.patches_combo.addItems(PATCH_BUDGETS)
        form.addRow("Max patches", self.patches_combo)

        self.batch_spin = QSpinBox(box)
        self.batch_spin.setRange(1, 64)
        form.addRow("Batch size", self.batch_spin)

        self.tokens_spin = QSpinBox(box)
        self.tokens_spin.setRange(16, 1024)
        self.tokens_spin.setSingleStep(16)
        form.addRow("Max new tokens", self.tokens_spin)

        self.padding_spin = QSpinBox(box)
        self.padding_spin.setRange(0, 16)
        form.addRow("Crop padding", self.padding_spin)

        self.nfkc_check = QCheckBox("Normalise text (NFKC)", box)
        form.addRow(self.nfkc_check)
        return box

    def _results_group(self) -> QWidget:
        """Where a finished analysis goes on disk, and how careful to be about it (P15).

        These are file-policy knobs, so they are grouped and worded like file policy: what
        gets written, where, named how, and what happens when something is already there.
        Every one of them is a `results.*` config key, so the answers outlive the window.
        """

        box = QGroupBox("Results", self)
        form = QFormLayout(box)

        self.autosave_check = QCheckBox("Save each result automatically", box)
        self.autosave_check.setToolTip(
            "Write the document as soon as a page finishes. Off keeps results in memory\n"
            "until Save results (in the Files dock) or the JSON pane's Save says otherwise.")
        form.addRow(self.autosave_check)

        self.save_dir_combo = QComboBox(box)
        self.save_dir_combo.addItems(["beside", "subdir"])
        self.save_dir_combo.setEditable(True)      # or type a folder of your own
        self.save_dir_combo.setToolTip(
            "beside: next to the page · subdir: one folder inside the page's folder\n"
            "or type a directory (relative to the project, ~/ accepted) for all results")
        form.addRow("Save to", self.save_dir_combo)

        self.subdir_edit = QLineEdit(box)
        self.subdir_edit.setPlaceholderText("animetext")
        self.subdir_edit.setToolTip("The folder created by subdir")
        form.addRow("Subfolder", self.subdir_edit)

        self.name_format_edit = QLineEdit(box)
        self.name_format_edit.setPlaceholderText("{stem}")
        self.name_format_edit.setToolTip(
            "Tokens: {stem} the page name without its extension, {name} with it,\n"
            "{timestamp} like 20261202-143015, {model} the detector variant.\n"
            "Text around a token is your prefix and suffix: ocr_{stem}_final")
        form.addRow("Name format", self.name_format_edit)

        self.overwrite_combo = QComboBox(box)
        for label, value in (("Keep both, never overwrite", "ours"),
                             ("Overwrite any file", "always"),
                             ("Skip if the file exists", "never")):
            self.overwrite_combo.addItem(label, value)
        self.overwrite_combo.setToolTip(
            "Our own earlier result for the same page is always replaced. The choice is\n"
            "about files we did not write: keep both under new names, replace, or skip.")
        form.addRow("If it exists", self.overwrite_combo)

        self.recall_check = QCheckBox("Show an earlier result when a page is clicked", box)
        self.recall_check.setToolTip(
            "Read the result back from disk when this session does not have it, saying\n"
            "where it came from. A page whose file has changed since is marked.")
        form.addRow(self.recall_check)
        return box

    def _order_group(self) -> QWidget:
        box = QGroupBox("Layout", self)
        form = QFormLayout(box)
        self.order_combo = QComboBox(box)
        for mode in READING_ORDERS:
            self.order_combo.addItem(READING_ORDER_LABELS[mode], mode)
        form.addRow("Reading order", self.order_combo)
        return box

    def _view_group(self) -> QWidget:
        """Overlay/label/fill/zoom — the `gui.*` section, so it exports and imports like
        everything else. The canvas is the *consumer*; nothing here draws anything."""
        box = QGroupBox("View", self)
        form = QFormLayout(box)
        self.overlay_check = QCheckBox("Show boxes", box)
        self.overlay_check.toggled.connect(self._on_view_changed)
        self.labels_check = QCheckBox("Show labels", box)
        self.labels_check.toggled.connect(self._on_view_changed)
        form.addRow(self.overlay_check)
        form.addRow(self.labels_check)

        self.opacity_spin = QDoubleSpinBox(box)
        self.opacity_spin.setRange(0.0, 1.0)
        self.opacity_spin.setSingleStep(0.02)
        self.opacity_spin.setDecimals(2)
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal, box)
        self.opacity_slider.setRange(0, 100)
        _link(self.opacity_slider, self.opacity_spin)
        self.opacity_spin.valueChanged.connect(self._on_view_changed)
        form.addRow("Fill", self.opacity_slider)

        self.zoom_combo = QComboBox(box)
        self.zoom_combo.addItem("Fit to view", "fit")
        self.zoom_combo.addItem("Actual size %", "percent")
        self.zoom_combo.currentIndexChanged.connect(self._on_view_changed)
        form.addRow("Zoom", self.zoom_combo)

        self.zoom_spin = QSpinBox(box)
        self.zoom_spin.setRange(ZOOM_MIN_PERCENT, ZOOM_MAX_PERCENT)
        self.zoom_spin.setSingleStep(25)
        self.zoom_spin.setSuffix(" %")
        self.zoom_spin.valueChanged.connect(self._on_zoom_spin_changed)
        form.addRow("Percent", self.zoom_spin)
        return box

    def _on_zoom_spin_changed(self, _value: int) -> None:
        """Typing a percentage *is* choosing percent mode — flip the combo with it."""
        if self._programmatic:
            return
        index = self.zoom_combo.findData("percent")
        if index >= 0 and self.zoom_combo.currentIndex() != index:
            self._programmatic = True
            try:
                self.zoom_combo.setCurrentIndex(index)
            finally:
                self._programmatic = False
        self.view_changed.emit()

    def set_view_zoom(self, mode: str, percent: int) -> None:
        """Mirror a zoom the canvas chose itself (its Fit/100% buttons, Ctrl+wheel).

        Written without firing `view_changed`: the canvas already has the value, and an
        echo back to it would be a loop with a float comparison at the end of it.
        """
        self._programmatic = True
        try:
            index = self.zoom_combo.findData(str(mode))
            if index >= 0:
                self.zoom_combo.setCurrentIndex(index)
            self.zoom_spin.setValue(int(percent))
        finally:
            self._programmatic = False

    def _on_view_changed(self, *_args) -> None:
        if not self._programmatic:
            self.view_changed.emit()

    def _run_group(self) -> QWidget:
        box = QGroupBox("Run", self)
        row = QHBoxLayout(box)
        self.generate_button = QPushButton("Generate", box)
        self.generate_button.setDefault(True)
        self.generate_button.clicked.connect(self.generate_requested)
        self.cancel_button = QPushButton("Cancel", box)
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_requested)
        row.addWidget(self.generate_button, 1)
        row.addWidget(self.cancel_button)
        return box

    def _config_group(self) -> QWidget:
        box = QGroupBox("Configuration", self)
        row = QHBoxLayout(box)
        self.export_button = QPushButton("Export…", box)
        self.export_button.clicked.connect(self.export_requested)
        self.import_button = QPushButton("Import…", box)
        self.import_button.clicked.connect(self.import_requested)
        row.addWidget(self.export_button)
        row.addWidget(self.import_button)
        row.addStretch(1)
        return box

    # -- model combo --------------------------------------------------------

    def set_models(self, catalog: Iterable[dict[str, Any]], *, offline: bool = False) -> None:
        """Fill the combo from `model_catalog()` records; offline hides what isn't bundled.

        Never fetches anything itself: the catalog comes from the caller (the window reads
        the on-disk store at startup, P7 can push a live Hub list later). Unbundled
        variants stay visible but disabled with a tooltip, so the combo does not silently
        change shape between online and offline runs.
        """
        self._programmatic = True
        self.model_combo.clear()
        self._catalog = list(catalog)
        for record in self._catalog:
            name = str(record.get("name"))
            bits = []
            if record.get("params_m"):
                bits.append(f"{record['params_m']} M params")
            if record.get("flops_g"):
                bits.append(f"{record['flops_g']} GFLOPs")
            if record.get("f1") is not None:
                bits.append(f"F1 {record['f1']}")
            if record.get("recommended_score_threshold") is not None:
                bits.append(f"recommended score {record['recommended_score_threshold']}")
            source = record.get("source", "hf")
            bits.append("weights: on-premises" if source == "bundled" else "weights: Hugging Face")
            item = self.model_combo.addItem(name)
            index = self.model_combo.count() - 1
            self.model_combo.setItemData(index, " | ".join(bits), Qt.ItemDataRole.ToolTipRole)
            if offline and source != "bundled":
                # QComboBox has no setItemEnabled: the view reads the model item's flags.
                self.model_combo.model().item(index).setEnabled(False)
                self.model_combo.setItemData(
                    index, "Not on premises; run scripts/fetch_models.py --variants "
                           f"{name}", Qt.ItemDataRole.ToolTipRole)
        self._programmatic = False

    def current_model(self) -> str:
        return self.model_combo.currentText()

    @property
    def model_count(self) -> int:
        return self.model_combo.count()

    def _on_model_text(self, text: str) -> None:
        if not self._programmatic and text:
            self.model_changed.emit(text)

    def _use_recommended_threshold(self) -> None:
        record = next((r for r in self._catalog
                       if r.get("name") == self.model_combo.currentText()), None)
        value = (record or {}).get("recommended_score_threshold")
        if value is None:
            preset = MODEL_PRESETS.get(self.model_combo.currentText(), {})
            value = preset.get("recommended_score_threshold")
        if value is not None:
            self.score_spin.setValue(float(value))

    # -- config boundary ----------------------------------------------------

    def apply_config(self, config: AppConfig) -> None:
        self._programmatic = True
        try:
            self.iou_spin.setValue(float(config.detection.iou_threshold))
            self.score_spin.setValue(float(config.detection.score_threshold))
            index = self.model_combo.findText(config.detection.model)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
            self.device_combo.setCurrentText(config.ocr.device)
            self.min_free_spin.setValue(int(config.ocr.min_free_vram_mb))
            self.patches_combo.setCurrentText(str(config.ocr.max_patches))
            self.batch_spin.setValue(int(config.ocr.batch_size))
            self.tokens_spin.setValue(int(config.ocr.max_new_tokens))
            self.padding_spin.setValue(int(config.ocr.crop_padding_px))
            self.nfkc_check.setChecked(bool(config.ocr.normalize_nfkc))
            self.autosave_check.setChecked(bool(config.results.autosave))
            self.save_dir_combo.setCurrentText(config.results.save_dir)
            self.subdir_edit.setText(config.results.subdir_name)
            self.name_format_edit.setText(config.results.filename_format)
            index = self.overwrite_combo.findData(config.results.overwrite)
            if index >= 0:
                self.overwrite_combo.setCurrentIndex(index)
            self.recall_check.setChecked(bool(config.results.recall))
            order_index = self.order_combo.findData(config.pipeline.reading_order)
            if order_index >= 0:
                self.order_combo.setCurrentIndex(order_index)
            self.overlay_check.setChecked(bool(config.gui.overlay_visible))
            self.labels_check.setChecked(bool(config.gui.labels_visible))
            self.opacity_spin.setValue(float(config.gui.fill_opacity))
            zoom_index = self.zoom_combo.findData(str(config.gui.zoom_mode))
            if zoom_index >= 0:
                self.zoom_combo.setCurrentIndex(zoom_index)
            self.zoom_spin.setValue(int(config.gui.zoom_percent))
            # P10.2: the bind fields describe the server, and an imported config carries them —
            # so they are filled here and `refresh_bind_hint()` says whether the running server
            # agrees with them.
            self.set_mcp_bind(config.mcp.host, config.mcp.port)
            self.set_mcp_profile(getattr(config.mcp, "profile", "full"))
            self.set_weights_destination(config.paths.weights_local)
        finally:
            self._programmatic = False
        self.set_offline(bool(config.paths.offline))

    def collect_into(self, config: AppConfig) -> AppConfig:
        """Copy the widget values onto a copy of `config` and return it."""
        out = AppConfig.from_dict(config.to_dict())
        out.detection.model = self.current_model()
        out.detection.iou_threshold = round(float(self.iou_spin.value()), 2)
        out.detection.score_threshold = round(float(self.score_spin.value()), 2)
        out.ocr.device = self.device_combo.currentText().strip() or "auto"
        out.ocr.min_free_vram_mb = int(self.min_free_spin.value())
        text = self.patches_combo.currentText()
        out.ocr.max_patches = "auto" if text == "auto" else int(text)
        out.ocr.batch_size = int(self.batch_spin.value())
        out.ocr.max_new_tokens = int(self.tokens_spin.value())
        out.ocr.crop_padding_px = int(self.padding_spin.value())
        out.ocr.normalize_nfkc = bool(self.nfkc_check.isChecked())
        out.results.autosave = bool(self.autosave_check.isChecked())
        out.results.save_dir = self.save_dir_combo.currentText().strip() or "beside"
        out.results.subdir_name = self.subdir_edit.text().strip() or "animetext"
        out.results.filename_format = self.name_format_edit.text().strip() or "{stem}"
        out.results.overwrite = self.overwrite_combo.currentData() or "ours"
        out.results.recall = bool(self.recall_check.isChecked())
        out.pipeline.reading_order = self.order_combo.currentData()
        out.gui.overlay_visible = bool(self.overlay_check.isChecked())
        out.gui.labels_visible = bool(self.labels_check.isChecked())
        out.gui.fill_opacity = round(float(self.opacity_spin.value()), 2)
        out.gui.zoom_mode = self.zoom_combo.currentData() or "fit"
        out.gui.zoom_percent = int(self.zoom_spin.value())
        return out

    # -- run-state helpers --------------------------------------------------

    def set_busy(self, busy: bool) -> None:
        self.generate_button.setEnabled(not busy)
        self.cancel_button.setEnabled(bool(busy))

    def set_offline(self, offline: bool) -> None:
        self.offline_badge.setText("OFFLINE" if offline else "")
        self.offline_badge.setVisible(bool(offline))

    # -- MCP server (P10.2) -------------------------------------------------
    #
    # The bind address used to be a CLI flag or a key in a JSON file, which left the one person
    # who has to type the address into a harness with no way to see or change it. Two fields and
    # a button fix that; the line at the top of this panel is what they describe.

    def _server_group(self) -> QWidget:
        box = QGroupBox("MCP server", self)
        form = QFormLayout(box)
        self.mcp_host_combo = QComboBox(box)
        self.mcp_host_combo.setEditable(True)
        self.mcp_host_combo.addItems(list(BIND_SUGGESTIONS))
        self.mcp_host_combo.setToolTip(
            "Which interface the MCP server listens on.\n"
            "127.0.0.1 — this machine only (the default, and the safe one).\n"
            "A machine's own address on a link you control — reachable from the other end of it.\n"
            "0.0.0.0 — every interface: on a machine with any other network, set mcp.auth_token.")
        self.mcp_host_combo.currentTextChanged.connect(lambda *_: self.refresh_bind_hint())
        form.addRow("Bind address", self.mcp_host_combo)

        self.mcp_port_spin = QSpinBox(box)
        # 0 is allowed because the server honours it: "bind anything free", which is the quickest
        # way out of a taken port and the one the README already offers on the command line.
        self.mcp_port_spin.setRange(0, 65535)
        self.mcp_port_spin.setSpecialValueText("0 (any free port)")
        self.mcp_port_spin.setValue(8765)
        self.mcp_port_spin.valueChanged.connect(lambda *_: self.refresh_bind_hint())
        form.addRow("Port", self.mcp_port_spin)

        self.mcp_rebind_button = QPushButton("Rebind", box)
        self.mcp_rebind_button.setToolTip(
            "Stop the server and start it again on the address above. Connected harnesses are "
            "dropped and must reconnect; if the new address cannot be bound, the previous one "
            "is restored and nothing is lost.")
        self.mcp_rebind_button.clicked.connect(self._rebind_pressed)
        form.addRow("", self.mcp_rebind_button)

        # Which tools an agent is offered. `simple` exists because a small model given twenty-one
        # tools spends its context deciding between them (the P8 field report listed sixteen it
        # never needed, several of them actively in the way). Like the address this is a property
        # of the server object, so it applies on Apply - not while the keys are still moving.
        self.mcp_profile_combo = QComboBox(box)
        self.mcp_profile_combo.addItem("All tools - operator", "full")
        self.mcp_profile_combo.addItem("Fewer tools - simple agent", "simple")
        self.mcp_profile_combo.setToolTip(
            "What an MCP session is offered.\n"
            "All tools — everything this server has: the GUI-side ones (zoom, overlay, highlight), "
            "config import/export, engine warm/unload.\n"
            "Fewer tools — the eight a page-reading agent needs (status, load, run, re-read, "
            "result, save, cancel, image info); the rest are withheld from the tool list.\n"
            "Press Apply toolset: it takes effect when the server is rebuilt, and a connected "
            "harness sees the new list when it reconnects.")
        form.addRow("Agent toolset", self.mcp_profile_combo)

        self.mcp_profile_button = QPushButton("Apply toolset", box)
        self.mcp_profile_button.setToolTip(
            "Restart the MCP server offering the toolset above. The address, port and token stay "
            "as they are; connected harnesses are dropped and reconnect.")
        self.mcp_profile_button.clicked.connect(self._apply_profile_pressed)
        form.addRow("", self.mcp_profile_button)

        self.mcp_bind_hint = QLabel("", box)
        self.mcp_bind_hint.setObjectName("hint")
        self.mcp_bind_hint.setWordWrap(True)
        form.addRow("", self.mcp_bind_hint)
        return box

    # -- agent toolset ------------------------------------------------------

    def mcp_profile_value(self) -> str:
        """The toolset the field reads right now (not necessarily what a server is offering)."""
        data = self.mcp_profile_combo.currentData()
        return str(data or "full")

    def set_mcp_profile(self, profile: str) -> None:
        """Select the toolset for `profile` without emitting a request (filling is not applying)."""
        wanted = str(profile or "full").strip().lower()
        self._programmatic = True
        try:
            index = self.mcp_profile_combo.findData(wanted)
            if index >= 0:
                self.mcp_profile_combo.setCurrentIndex(index)
        finally:
            self._programmatic = False

    def _apply_profile_pressed(self) -> None:
        self.mcp_profile_requested.emit(self.mcp_profile_value())

    def mcp_bind_values(self) -> tuple:
        """(host, port) as the fields read right now — not necessarily what is bound."""
        return (self.mcp_host_combo.currentText().strip() or "127.0.0.1",
                int(self.mcp_port_spin.value()))

    def set_mcp_bind(self, host: str, port: int) -> None:
        """Fill the two fields from a config document, without firing a rebind."""
        self._programmatic = True
        try:
            index = self.mcp_host_combo.findText(str(host))
            if index >= 0:
                self.mcp_host_combo.setCurrentIndex(index)
            else:
                self.mcp_host_combo.setEditText(str(host))
            self.mcp_port_spin.setValue(int(port))
        finally:
            self._programmatic = False
        self.refresh_bind_hint()

    def refresh_bind_hint(self) -> None:
        """Say what the fields and the running server do not agree about (live, as you type)."""
        host, port = self.mcp_bind_values()
        if not is_bind_host(host):
            self.mcp_bind_hint.setText("Not an address: a dotted IPv4, an IPv6 literal in "
                                       "brackets, or a host name — no port, no http://")
            return
        if self._mcp_endpoint:
            want = f"http://{host}:{port}/mcp"
            if self._mcp_endpoint.rstrip("/") != want.rstrip("/"):
                self.mcp_bind_hint.setText(f"the server is still on {self._mcp_endpoint} — "
                                           f"press Rebind for {want}")
                return
        self.mcp_bind_hint.setText("")

    def _rebind_pressed(self) -> None:
        self.mcp_bind_requested.emit(*self.mcp_bind_values())

    # -- access (P10.3) -----------------------------------------------------

    def _access_group(self) -> QWidget:
        box = QGroupBox("Access", self)
        form = QFormLayout(box)
        self.hf_token_edit = QLineEdit(box)
        self.hf_token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.hf_token_edit.setClearButtonEnabled(True)
        self.hf_token_edit.setPlaceholderText("hf_…")
        self.hf_token_edit.setToolTip(
            "A HUGGING FACE token, for the gated detection repo when the weights are not on "
            "disk — a string starting with \"hf_\", from " + HF_TOKEN_URL + ". Not a GitHub "
            "token (github_pat_…/ghp_…): Hugging Face refuses those, always.\n\n"
            "It lives in memory for this run only: never written to a config file, never in an "
            "export, never in a log. The OCR model and the bundled weights are public and need "
            "nothing here.")
        self.hf_token_edit.textChanged.connect(self._token_state_changed)
        self.hf_token_show_check = QCheckBox("Show", box)
        self.hf_token_show_check.setToolTip("Reveal what you typed, to check it")
        self.hf_token_show_check.toggled.connect(self._token_echo_changed)
        token_row = QHBoxLayout()
        token_row.addWidget(self.hf_token_edit, 1)
        token_row.addWidget(self.hf_token_show_check)
        form.addRow("HF token", token_row)

        self.hf_token_button = QPushButton("Use token", box)
        self.hf_token_button.setToolTip(
            "Hand the token to the engines. Empty text and press again to forget it and fall "
            "back to $HF_TOKEN or a token file.")
        self.hf_token_button.clicked.connect(self._token_pressed)
        form.addRow("", self.hf_token_button)

        self.hf_token_status = QLabel("", box)
        self.hf_token_status.setObjectName("hint")
        self.hf_token_status.setWordWrap(True)
        form.addRow("", self.hf_token_status)

        #: Separate from the line above on purpose: that one reports what the engines hold, this
        #: one reports what was just typed into the field. They are two different questions, and
        #: the second one has a wrong answer worth catching before the button is pressed — the
        #: wrong token arrives as a minute of silent 401s, not as a message (D106).
        self.hf_token_hint = QLabel("", box)
        self.hf_token_hint.setObjectName("hint")
        self.hf_token_hint.setWordWrap(True)
        self.hf_token_hint.setVisible(False)
        form.addRow("", self.hf_token_hint)
        return box

    def token_shape_warning(self) -> str:
        """What is wrong with what is in the field right now, or '' if nothing is."""
        return describe_hf_token(self.hf_token_value())["message"]

    def hf_token_value(self) -> str:
        return self.hf_token_edit.text().strip()

    def set_hf_token_state(self, text: str) -> None:
        """What the engines have now — the source and its length, never the value."""
        self.hf_token_status.setText(text)
        self.hf_token_edit.setPlaceholderText("hf_…" if not text else text)

    def set_weights_hint(self, text: str, action=None) -> None:
        """One line under the model list: where the weights are, and what would put them here.

        `action` is a `(label, key)` pair, and turns the line into the offer the gate computed --
        a thing the user can click instead of a thing they have to read and then type. Plain text
        stays plain text, selectable, with no pointer affordance.
        """
        flags = Qt.TextInteractionFlag.TextSelectableByMouse
        if action:
            label, key = action
            self.weights_hint.setText(f"{escape(text)} <a href=\"{escape(str(key))}\">"
                                      f"{escape(str(label))}</a>")
            flags |= Qt.TextInteractionFlag.TextBrowserInteraction
        else:
            self.weights_hint.setText(text)
        self.weights_hint.setTextInteractionFlags(flags)
        self.weights_hint.setVisible(bool(text))

    def _token_echo_changed(self, shown: bool) -> None:
        self.hf_token_edit.setEchoMode(QLineEdit.EchoMode.Normal if shown
                                       else QLineEdit.EchoMode.Password)

    def _token_state_changed(self, _text: str) -> None:
        if not self._programmatic:
            self.hf_token_button.setEnabled(True)
        shape = describe_hf_token(_text.strip())
        shown = f"[!] {shape['message']}" if shape["message"] else ""
        self.hf_token_hint.setText(shown)
        self.hf_token_hint.setVisible(bool(shown))

    def _token_pressed(self) -> None:
        self.hf_token_requested.emit(self.hf_token_value())

    def focus_hf_token(self) -> None:
        """Put the cursor in the token field. The gate offers this instead of a lecture.

        The offer arrives because the weights were refused or absent, so the useful next
        gesture is typing, not reading: scroll to the field, focus it, and leave whatever is
        there selected (P13.1).
        """

        self.hf_token_edit.setVisible(True)
        self.hf_token_edit.setEnabled(True)
        self.hf_token_edit.setFocus()
        self.hf_token_edit.selectAll()
