"""The weights destination switch: the config key `paths.weights_local`, now on screen (P13.3).

The operator asked for "a GUI switch to offer the option of creating / saving to a local model
folder instead of the huggingface cache". The key existed and the gate honoured it; the switch is
what was missing. These tests hold the three promises a switch like that has to keep: it applies
when it is pressed and not while it is being typed, it decides where the *next* bytes go without
moving a single byte that is already here (D112), and the one button that does copy files names
every file it touched (D114).
"""

from __future__ import annotations

import os
from pathlib import Path

from animetext_studio.core import hf_cache as hfc
from animetext_studio.core import weights_gate as wg
from animetext_studio.core.config import AppConfig
from animetext_studio.core.jobs import JobManager
from animetext_studio.core.pipeline import Pipeline, engines_from_config
from animetext_studio.gui.main_window import MainWindow

REPO = "deepghs/AnimeText_yolo"
VARIANT = "yolo12l_animetext"


def _window(tmp_path, monkeypatch, *, weights_local="", cached=None, offline=True):
    """A window on a machine whose cache may or may not hold one complete weight file.

    `ensure_weights` is wrapped rather than replaced: the kwargs the window hands it are the
    thing under test here (a destination that never reaches the gate is not a switch), and the
    real gate still runs, on a cache the test built and with the network stopped underneath it.
    """

    monkeypatch.setattr(wg.hf_token, "find_token", lambda *a, **k: (None, None))
    monkeypatch.setattr(wg.hf_cache, "hub_reachable", lambda *a, **k: not offline)
    seen: list[dict] = []
    real = wg.ensure_weights

    def spy(*args, **kwargs):
        seen.append(dict(kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(wg, "ensure_weights", spy)

    def _seam(repo_id, filename, tok, cache_dir, progress, local_dir=None):
        raise RuntimeError("no network in a unit test")

    monkeypatch.setattr(wg, "_download", _seam)

    cache = tmp_path / "hub-cache"
    cache.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    if cached:
        _fake_complete_cached_weight(cache, cached)

    cfg = AppConfig.default()
    bundle = tmp_path / "empty-bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    cfg.paths.models_dir = str(bundle)
    cfg.paths.hf_cache_dir = str(cache)
    cfg.detection.model = VARIANT
    cfg.paths.offline = offline
    cfg.paths.weights_local = weights_local
    engines = engines_from_config(cfg, mock=True)
    window = MainWindow(JobManager(Pipeline(engines.detection, engines.ocr, cfg)), cfg)
    window.show()
    window._seen = seen
    window._cache = cache
    # Every sentence the window says is kept: a switch's promise and the verdict that follows
    # it land on the same status line, and whoever is testing wants both, in order.
    window._said = []
    said = window._say

    def _record(message: str) -> None:
        window._said.append(str(message))
        said(message)

    window._say = _record
    return window


def _fake_complete_cached_weight(cache: Path, variant: str, size: int = 2_000_000) -> Path:
    """A cache entry the disk itself approves of: a relative symlink onto real bytes."""

    root = cache / ("models--" + REPO.replace("/", "--"))
    rev = "a180c191bfdb9f0e31b57e7de567e7b6bac50f84"
    snap = root / "snapshots" / rev / variant
    snap.mkdir(parents=True, exist_ok=True)
    (root / "refs").mkdir(parents=True, exist_ok=True)
    (root / "refs" / "main").write_text(rev)
    (root / "blobs").mkdir(parents=True, exist_ok=True)
    blob = root / "blobs" / "etag-real"
    blob.write_bytes(b"\x00" * size)
    link = snap / "model.onnx"
    os.symlink(os.path.relpath(blob, link.parent), link)
    return blob


def _settled(window, qtbot, attr="_weights_checking"):
    """Wait for the worker to have reported -- and for a copy to have started before waiting.

    `_weights_copying` is False before the first press as well as after the last one, so a
    plain "wait until it is False" would pass instantly and test a race.
    """

    qtbot.waitUntil(lambda: not getattr(window, attr, True), timeout=30000)


def _copied(window, qtbot, folder):
    with qtbot.waitSignal(window.weights_copy_ready, timeout=30000) as blocker:
        assert window.copy_weights_local(folder) is True
    return blocker.args[0]


class TestResolvingTheFolder:
    def test_an_empty_setting_means_the_hub_cache(self):
        assert wg.resolve_local_dir("") is None and wg.resolve_local_dir(None) is None

    def test_a_bare_name_lives_under_the_project_root(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wg, "project_root", lambda: tmp_path)
        assert wg.resolve_local_dir("weights-here") == tmp_path / "weights-here"

    def test_an_absolute_path_is_taken_as_given(self, tmp_path):
        assert wg.resolve_local_dir(tmp_path / "x") == tmp_path / "x"

    def test_a_home_relative_path_is_expanded(self, tmp_path, monkeypatch):
        # HOME is pointed at a temporary directory rather than at somebody's real one:
        # the assertion is the same, and no machine's layout ends up in the repository.
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        assert wg.resolve_local_dir("~/weights") == tmp_path / "weights"


class TestTheSwitchOnScreen:
    def test_it_starts_on_the_cache_the_default_says(self, qtbot, tmp_path, monkeypatch):
        window = _window(tmp_path, monkeypatch)
        assert window.panel.weights_cache_radio.isChecked()
        assert not window.panel.weights_local_radio.isChecked()
        assert not window.panel.weights_local_edit.isEnabled()
        assert "Hugging Face cache" in window.panel.weights_local_hint.text()
        window.close()

    def test_a_config_with_a_folder_arrives_filled_in(self, qtbot, tmp_path, monkeypatch):
        window = _window(tmp_path, monkeypatch, weights_local=str(tmp_path / "weights-here"))
        assert window.panel.weights_local_radio.isChecked()
        assert window.panel.weights_local_edit.text() == str(tmp_path / "weights-here")
        assert window.panel.weights_local_edit.isEnabled()
        assert str(tmp_path / "weights-here") in window.panel.weights_local_hint.text()
        window.close()

    def test_typing_is_not_applying(self, qtbot, tmp_path, monkeypatch):
        window = _window(tmp_path, monkeypatch)
        window.panel.weights_local_radio.setChecked(True)
        window.panel.weights_local_edit.setText(str(tmp_path / "typed-but-not-applied"))
        assert window._config.paths.weights_local == ""
        # An export is faithful to what is in force, not to what is in the field.
        assert window.panel.collect_into(window._config).paths.weights_local == ""
        window.close()

    def test_pressing_the_button_moves_the_destination_and_asks_the_disk_again(
            self, qtbot, tmp_path, monkeypatch):
        dest = tmp_path / "weights-here"
        window = _window(tmp_path, monkeypatch, cached=VARIANT)
        blob = next(window._cache.rglob("etag-real"))
        before = {p: p.stat().st_size for p in window._cache.rglob("*") if p.is_file()}

        window.panel.weights_destination_requested.emit(str(dest))
        _settled(window, qtbot)

        assert window._config.paths.weights_local == str(dest)
        assert dest.is_dir(), "the switch creates the folder it was given"
        # The check that followed used the folder, not the cache.
        assert window._seen, "applying the switch must re-read the disk"
        assert window._seen[-1]["local_dir"] == dest
        assert any("nothing was moved" in m for m in window._said), window._said
        # D112: not one byte of somebody's cache was rearranged.
        assert {p: p.stat().st_size for p in window._cache.rglob("*") if p.is_file()} == before
        assert blob.is_file()
        assert list(dest.rglob("*")) == [], "applying a destination fetches nothing either"
        window.close()

    def test_a_bare_name_is_applied_under_the_project_root(
            self, qtbot, tmp_path, monkeypatch):
        monkeypatch.setattr(wg, "project_root", lambda: tmp_path / "project")
        window = _window(tmp_path, monkeypatch)
        window.panel.weights_local_radio.setChecked(True)
        window.panel.weights_local_edit.setText("weights-here")
        window.panel.weights_local_apply.click()
        _settled(window, qtbot)

        want = tmp_path / "project" / "weights-here"
        assert window._config.paths.weights_local == str(want)
        assert want.is_dir()
        window.close()

    def test_a_folder_that_cannot_be_written_is_refused_without_changing_anything(
            self, qtbot, tmp_path, monkeypatch):
        blocked = tmp_path / "a-file"
        blocked.write_text("not a directory")
        window = _window(tmp_path, monkeypatch)

        assert window.apply_weights_destination(str(blocked / "weights")) is False
        assert window._config.paths.weights_local == ""
        assert "cannot be used" in window.status_label.text()
        window.close()

    def test_switching_back_to_the_cache_leaves_the_folder_and_its_files_alone(
            self, qtbot, tmp_path, monkeypatch):
        dest = tmp_path / "weights-here"
        window = _window(tmp_path, monkeypatch, cached=VARIANT)
        window.apply_weights_destination(str(dest))
        _settled(window, qtbot)
        kept = dest / VARIANT
        kept.mkdir(parents=True, exist_ok=True)
        (kept / "model.onnx").write_bytes(b"mine")

        assert window.apply_weights_destination("") is True
        _settled(window, qtbot)
        assert window._config.paths.weights_local == ""
        assert (kept / "model.onnx").read_bytes() == b"mine"
        assert window._seen[-1]["local_dir"] is None
        window.close()


class TestCopyingWhatIsCached:
    def test_one_press_copies_and_names_every_file_it_touched(self, qtbot, tmp_path, monkeypatch):
        """The sequence a person actually performs: choose the folder, then copy into it."""

        dest = tmp_path / "weights-here"
        window = _window(tmp_path, monkeypatch, cached=VARIANT)
        blob = next(window._cache.rglob("etag-real"))
        assert hfc.inspect_file(REPO, f"{VARIANT}/model.onnx",
                                cache_dir=str(window._cache)).state == hfc.COMPLETE
        window.apply_weights_destination(str(dest))
        _settled(window, qtbot)

        _copied(window, qtbot, str(dest))
        out = dest / VARIANT / "model.onnx"
        assert out.is_file() and out.stat().st_size == blob.stat().st_size
        # A copy, never a move: the cache keeps its own files (D112, D113).
        assert blob.is_file()
        said = " / ".join(window._said)
        assert "copied 1 file" in said, window._said
        assert f"{VARIANT}/model.onnx" in said, window._said   # D114: every path, named
        assert "keeps its copies" in said, window._said
        # And the line under the switch ends up stating the fact, not the ceremony.
        qtbot.waitUntil(lambda: "1 variant(s) there"
                        in window.panel.weights_local_hint.text(), timeout=30000)
        window.close()

    def test_a_destination_that_was_never_applied_is_not_a_destination(
            self, qtbot, tmp_path, monkeypatch):
        window = _window(tmp_path, monkeypatch)
        window.panel.weights_local_radio.setChecked(True)
        window.panel.weights_local_edit.setText(str(tmp_path / "typed-only"))
        # The copy button reports the field, and the field has not been applied: the folder it
        # names is created by the copy, which is what the operator asked for by pressing it.
        out = _copied(window, qtbot, window.panel.weights_destination_value())
        assert window._config.paths.weights_local == ""      # nothing applied behind the click
        assert out.moved == []                               # and the cache holds nothing here
        window.close()

    def test_nothing_is_copied_to_the_cache_itself(self, qtbot, tmp_path, monkeypatch):
        window = _window(tmp_path, monkeypatch, cached=VARIANT)
        before = {p: p.stat().st_size for p in window._cache.rglob("*") if p.is_file()}
        assert window.copy_weights_local("") is False
        assert "switch to a folder" in window.status_label.text()
        assert {p: p.stat().st_size for p in window._cache.rglob("*") if p.is_file()} == before
        window.close()
