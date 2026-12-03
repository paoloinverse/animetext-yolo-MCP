"""`DatasetDock` — a folder of images, listed, clickable, queueable (P10.4).

Three things the shell never had, and one thing it deliberately does not do:

* **see what is in a folder** — one row per image name, naturally sorted, so `page2.png` comes
  before `page10.png` (a lexicographic list puts them the other way round, which is how you end
  up reading a chapter out of order);
* **click a name to display it** — no dialog, no typing a path;
* **pick one, or pick seven, and queue them** — `ExtendedSelection`, so Ctrl-click and
  Shift-range both work, and "process these" means the ones you pointed at.

What it does *not* do is own a worker thread or a second queue. The window runs each queued page
through `JobManager`, which is single-flight by decision D43, so a batch is a sequence of ordinary
jobs — the same path a Generate click takes, the same progress bar, the same Cancel. That is also
why the MCP is unaffected: an incoming `run_pipeline` meets exactly the `BUSY` it has always met,
and between pages the engine is free for whoever asks first.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QDockWidget, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMenu, QPushButton, QVBoxLayout, QWidget,
)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}

_NATURAL = re.compile(r"(\d+)")

#: what a processed file is marked with in the list — a batch you can read at a glance
DONE_MARK = "\u2713"
FAILED_MARK = "\u2717"
#: A file in the folder with no stored result yet (P16). Distinct from an empty list, because
#: "this folder has nothing in it" and "this folder has nothing done to it yet" are different
#: sentences, and a dock that renders both as a blank panel makes the user re-check the folder.
PENDING_MARK = "\u2014"


def natural_key(name: str):
    """`page10` after `page2`: digits compare as numbers, everything else as text."""
    return [int(part) if part.isdigit() else part.lower()
            for part in _NATURAL.split(str(name))]


def list_images(folder: Union[str, Path]) -> list[Path]:
    """The image files in one folder, naturally sorted. Not recursive, and it does not open them.

    "Is it an image" is decided on the suffix and nothing else: a folder of 800 pages must list
    instantly, and a file that lies about its suffix fails at load with a named error, which is
    the same thing that happens when it is browsed to by hand.
    """
    root = Path(str(folder))
    if not root.is_dir():
        return []
    try:
        entries = [p for p in root.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    except OSError:
        return []
    return sorted(entries, key=lambda p: natural_key(p.name))


class DatasetDock(QDockWidget):
    """A closable list of the images in a folder, with the queue buttons on the bottom."""

    #: one file name was clicked — the window decides whether it can be displayed now
    display_requested = Signal(str)
    #: "process these", in the order they are listed (a single selection is a one-item list)
    queue_requested = Signal(list)
    #: the pending queue should be dropped
    stop_requested = Signal()
    #: "write everything this session analysed" — the window owns the store (P15.3 d)
    save_all_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None, *, store=None) -> None:
        # `store` is the results store, used only to annotate rows with what has already been
        # read; it is optional so the dock stays usable (and testable) without one.
        self._store = store
        self._start_folder = ""
        super().__init__("Dataset", parent)
        self.setObjectName("DatasetDock")
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea
                             | Qt.DockWidgetArea.RightDockWidgetArea)
        self.setMinimumWidth(240)

        body = QWidget(self)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        folder_row = QHBoxLayout()
        self.folder_edit = QLineEdit(body)
        self.folder_edit.setPlaceholderText("a folder of images…")
        self.folder_edit.setReadOnly(True)
        self.folder_browse_button = QPushButton("Folder…", body)
        self.folder_browse_button.clicked.connect(self._browse)
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(self.folder_browse_button)
        layout.addLayout(folder_row)

        self.list = QListWidget(body)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setUniformItemSizes(True)
        self.list.setAlternatingRowColors(True)
        self.list.itemClicked.connect(self._clicked)
        self.list.itemDoubleClicked.connect(lambda *_: self._queue_selected())
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        layout.addWidget(self.list, 1)

        buttons = QHBoxLayout()
        self.show_button = QPushButton("Show", body)
        self.show_button.setToolTip("Display the selected file (a single click already does this)")
        self.show_button.clicked.connect(lambda: self._show_first_selected())
        self.queue_button = QPushButton("Queue selected", body)
        self.queue_button.setToolTip("Process the selected file(s), one after another")
        self.queue_button.clicked.connect(self._queue_selected)
        self.queue_all_button = QPushButton("Queue all", body)
        self.queue_all_button.setToolTip("Process every file in this folder, in order")
        self.queue_all_button.clicked.connect(self._queue_all)
        self.stop_button = QPushButton("Stop", body)
        self.stop_button.setToolTip("Drop the pages that have not started")
        self.stop_button.clicked.connect(self.stop_requested)
        self.save_all_button = QPushButton("Save results", body)
        self.save_all_button.setToolTip(
            "Write every page analysed this session to disk. Each file is named and placed "
            "by the Results settings; a file this app did not write is never overwritten.")
        self.save_all_button.clicked.connect(self.save_all_requested)
        for widget in (self.show_button, self.queue_button, self.queue_all_button,
                       self.save_all_button, self.stop_button):
            buttons.addWidget(widget)
        layout.addLayout(buttons)

        self.count_label = QLabel("no folder open", body)
        self.count_label.setObjectName("hint")
        self.count_label.setWordWrap(True)
        layout.addWidget(self.count_label)
        self.setWidget(body)
        self._paths: list[Path] = []
        self._pending = self._total = self._failed = self._done = 0
        self._running = ""
        self._refresh_count()

    # -- content ------------------------------------------------------------

    def set_entries(self, folder: Union[str, Path], paths: Sequence[Union[str, Path]]) -> None:
        """Fill the list. The dock does not scan a folder it is not handed (P10.4)."""
        self._paths = [Path(str(p)) for p in paths]
        self.folder_edit.setText(str(folder))
        self.list.clear()
        self._running = ""
        for path in self._paths:
            read = self._has_result(path)
            item = QListWidgetItem(path.name if read else f"{PENDING_MARK} {path.name}", self.list)
            item.setToolTip(str(path) if read else f"{path} \u2014 no stored result yet")
            item.setData(Qt.ItemDataRole.UserRole, str(path))
        self._refresh_count()

    def entries(self) -> list[str]:
        return [str(p) for p in self._paths]

    def entry_count(self) -> int:
        return len(self._paths)

    def selected_paths(self) -> list[str]:
        """Selected files, in list order (not in the order they were clicked)."""
        rows = sorted(self.list.row(item) for item in self.list.selectedItems())
        return [str(self._paths[row]) for row in rows if 0 <= row < len(self._paths)]

    # -- batch state, rendered as one line and a mark per file ---------------

    def set_queue_state(self, pending: int, total: int, *, done: Optional[int] = None,
                        running: str = "", failed: int = 0) -> None:
        """Where the batch is: what is queued, what came back, what is on the machine now."""
        self._pending, self._total, self._failed = int(pending), int(total), int(failed)
        self._done = int(done) if done is not None else max(0, int(total) - int(pending))
        self._running = str(running or "")
        self._render_state()

    def _render_state(self) -> None:
        parts = [f"{len(self._paths)} file(s)"]
        if self._total:
            parts.append(f"queued {self._pending}")
            parts.append(f"done {self._done}/{self._total}")
            if self._failed:
                parts.append(f"failed {self._failed}")
            if self._running:
                parts.append(f"running: {self._running}")
        self.count_label.setText(" · ".join(parts))

    def mark_result(self, path: Union[str, Path], ok: bool = True) -> None:
        """Tick (or cross) one file, so a finished batch reads as a checklist."""
        item = self._item_for(path)
        if item is None:
            return
        name = Path(str(path)).name
        base = item.text()
        for mark in (DONE_MARK, FAILED_MARK, PENDING_MARK):
            if base.startswith(mark):
                base = base[len(mark):].strip()
        item.setText(f"{DONE_MARK if ok else FAILED_MARK} {name}")
        item.setToolTip(f"{'read' if ok else 'failed'}: {path}")

    def _has_result(self, path) -> bool:
        """Whether a result for this file is already stored, as the store answers it.

        No store means no opinion, and an unannotated list is honest; guessing from filenames
        would be the same lie in the other direction.
        """
        if self._store is None:
            return True
        try:
            return bool(self._store.get(path) or self._store.find_on_disk(path))
        except Exception:                              # a diagnostic never becomes the listing
            return True

    def _item_for(self, path: Union[str, Path]) -> Optional[QListWidgetItem]:
        wanted = str(Path(str(path)))
        for row in range(self.list.count()):
            item = self.list.item(row)
            if item is not None and str(item.data(Qt.ItemDataRole.UserRole) or "") == wanted:
                return item
        return None

    # -- signals ------------------------------------------------------------

    def _clicked(self, item: Optional[QListWidgetItem]) -> None:
        if item is not None:
            self.display_requested.emit(str(item.data(Qt.ItemDataRole.UserRole) or ""))

    def _show_first_selected(self) -> None:
        paths = self.selected_paths()
        if paths:
            self.display_requested.emit(paths[0])

    def _queue_selected(self) -> None:
        paths = self.selected_paths()
        if paths:
            self.queue_requested.emit(paths)

    def _queue_all(self) -> None:
        if self._paths:
            self.queue_requested.emit([str(p) for p in self._paths])

    def set_start_folder(self, path) -> None:
        """Where `Folder…` should open when the list itself knows nothing yet (P16).

        Without this the dialog opens on the process working directory, which for an app started
        from a terminal is wherever it happened to be launched — a third place the user did not
        choose. The window hands over the dataset folder it last browsed or opened.
        """
        text = str(path or "").strip()
        self._start_folder = text

    def _browse(self) -> None:
        # The listed folder first (it is the one on screen), then the folder the app was last
        # shown, and only then the working directory — which is the answer nobody picks.
        start = self.folder_edit.text() or self._start_folder or str(Path.cwd())
        folder = QFileDialog.getExistingDirectory(self, "Open a folder of images", start)
        if folder:
            self.set_entries(folder, list_images(folder))

    def _menu(self, pos) -> None:
        if not self.list.selectedItems():
            return
        menu = QMenu(self)
        selected = self.selected_paths()
        show = menu.addAction("Show this file" if len(selected) == 1
                              else f"Show {selected[0].split('/')[-1]}")
        queue = menu.addAction(f"Queue {len(selected)} file(s)" if len(selected) > 1
                               else "Queue this file")
        chosen = menu.exec(self.list.viewport().mapToGlobal(pos))
        if chosen is queue:
            self.queue_requested.emit(selected)
        elif chosen is show:
            self.display_requested.emit(selected[0])

    def _refresh_count(self) -> None:
        self.count_label.setText(f"{len(self._paths)} file(s)"
                                 if self._paths else "no folder open")


def folder_of(paths: Iterable[Union[str, Path]]) -> Optional[str]:
    """The folder a list of files came from, or None when they did not come from one place."""
    parents = {str(Path(str(p)).parent) for p in paths}
    return parents.pop() if len(parents) == 1 else None
