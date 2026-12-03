"""The dataset dock lists the folder it was shown, and says what has not been read (P16).

Two complaints from live use, both about a panel that shows nothing: `Files` on an empty dock
opened a dialog instead of listing the folder the app already knew, and `Folder…` opened on the
process working directory. The row marks answer the third: an empty list and an unread folder used
to look identical.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QFileDialog                       # noqa: E402

from animetext_studio.gui.dataset import (DONE_MARK, PENDING_MARK,  # noqa: E402
                                          DatasetDock, list_images)


class StubStore:
    """The results store, reduced to what the dock asks it."""

    def __init__(self, read=()):
        self.read = {str(Path(p)) for p in read}

    def get(self, path):
        return object() if str(Path(path)) in self.read else None

    def find_on_disk(self, path):
        return Path(path) if str(Path(path)) in self.read else None


@pytest.fixture(autouse=True)
def _qt(qapp):
    """Every test here builds real widgets, and Qt aborts the process without an application.

    Requesting `qapp` through a fixture rather than constructing a QApplication by hand keeps the
    one instance pytest-Qt manages, which is what every other GUI test in this suite does.
    """
    return qapp


@pytest.fixture()
def pages(tmp_path):
    for name in ("010.jpg", "002.jpg", "001.jpg", "notes.txt"):
        (tmp_path / name).write_bytes(b"not really a jpeg, and that is fine here")
    return tmp_path


def rows(dock):
    return [dock.list.item(i).text() for i in range(dock.list.count())]


def test_the_folder_is_listed_in_page_order(pages):
    dock = DatasetDock()
    dock.set_entries(pages, list_images(pages))
    assert [Path(p).name for p in dock.entries()] == ["001.jpg", "002.jpg", "010.jpg"]


def test_without_a_store_the_dock_has_no_opinion_and_marks_nothing(pages):
    """No store is not "nothing has been read": it is no evidence, so no mark (P16)."""
    dock = DatasetDock()
    dock.set_entries(pages, list_images(pages))
    assert rows(dock) == ["001.jpg", "002.jpg", "010.jpg"]


def test_a_store_that_has_read_nothing_marks_every_row(pages):
    dock = DatasetDock(store=StubStore())
    dock.set_entries(pages, list_images(pages))
    assert rows(dock) == [f"{PENDING_MARK} {n}" for n in ("001.jpg", "002.jpg", "010.jpg")]


def test_a_page_with_a_stored_result_is_marked_and_one_without_says_so(pages):
    one = pages / "001.jpg"
    dock = DatasetDock(store=StubStore([one]))
    dock.set_entries(pages, list_images(pages))
    assert dock.list.item(0).text() == "001.jpg"
    assert "no stored result" in dock.list.item(1).toolTip()


def test_reading_a_pending_page_replaces_the_dash_with_a_tick(pages):
    dock = DatasetDock(store=StubStore())            # nothing read yet: every row is a dash
    dock.set_entries(pages, list_images(pages))
    assert dock.list.item(0).text().startswith(PENDING_MARK)
    dock.mark_result(pages / "001.jpg", ok=True)
    assert dock.list.item(0).text() == f"{DONE_MARK} 001.jpg"


def test_folder_dialog_opens_on_the_known_folder_not_the_working_directory(tmp_path, pages,
                                                                            monkeypatch):
    seen = {}

    def fake(parent, title, start, *a, **k):
        seen["start"] = start
        return ""                                     # cancelled: the point is where it opened

    monkeypatch.chdir(tmp_path)                       # cwd is exactly what must NOT be used
    dock = DatasetDock()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(fake))
    assert Path(dock.folder_edit.text() or "x").name != pages.name   # nothing listed yet
    dock.set_start_folder(pages)
    dock._browse()
    assert Path(seen["start"]) == pages
