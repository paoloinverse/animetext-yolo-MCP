import os
import threading
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from animetext_studio.core.types import StudioError
from animetext_studio.engines import detection as det

VARIANT = "yolo12m_animetext"


class OneSessionBackend:
    """Stands in for the parent's Hub path, counting how often a session is opened."""

    instances = []

    def __init__(self, repo_id, hf_token=None):
        self.repo_id = repo_id
        self._hf_token = hf_token
        self._models = {}
        self._model_names = [VARIANT]
        self.opened = []
        self.meta_calls = []
        OneSessionBackend.instances.append(self)

    def _check_model_name(self, name):
        if name not in self._model_names:
            raise ValueError(f"unknown model {name}")

    def _open_model(self, model_name):
        self.opened.append(threading.get_ident())
        return ("SESSION", 640, ["text_block"], threading.Lock())

    def _get_model_type(self, model_name):
        return "yolo"

    def _get_default_thresholds(self, model_name):
        return 0.25

    def clear(self):
        self._models.clear()


@pytest.fixture
def backend(monkeypatch, tmp_path):
    OneSessionBackend.instances.clear()
    monkeypatch.setattr(det, "_import_yolo_model", lambda: OneSessionBackend)
    monkeypatch.setattr(det, "_preflight_hub", lambda *a, **k: None)
    return OneSessionBackend


def open_from_threads(backend_cls, calls):
    engine = det.DetectionEngine(models_dir=str(Path("tmp_nonexistent_bundle_xyz")))
    yolo = engine._ensure_yolo()
    assert isinstance(yolo, backend_cls)
    gate = threading.Barrier(calls, timeout=30)

    def worker():
        gate.wait()
        yolo._open_model(VARIANT)

    threads = [threading.Thread(target=worker) for _ in range(calls)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
        assert not t.is_alive()
    return yolo


class TestSessionCache:
    def test_the_key_has_no_thread_in_it(self):
        key = det._session_key(VARIANT)
        assert key == (os.getpid(), VARIANT)
        assert threading.get_ident() not in key

    def test_six_job_threads_open_one_session(self, backend):
        """The app starts a thread per job; that must not mean a copy of the weights per click."""
        yolo = open_from_threads(backend, 6)
        assert len(yolo.opened) == 1, f"opened {len(yolo.opened)} sessions for 6 callers"

    def test_the_session_is_the_same_object_for_every_caller(self, backend):
        yolo = open_from_threads(backend, 4)
        seen = {id(yolo._open_model(VARIANT)) for _ in range(5)}
        assert len(seen) == 1

    def test_two_models_keep_two_sessions(self, backend):
        engine = det.DetectionEngine(models_dir=str(Path("tmp_nonexistent_bundle_xyz")))
        yolo = engine._ensure_yolo()
        yolo._model_names = [VARIANT, "yolo12s_animetext"]
        yolo._open_model(VARIANT)
        yolo._open_model("yolo12s_animetext")
        assert len(yolo.opened) == 2


class TestFailureCarriesItsReason:
    def test_a_generic_backend_failure_says_why(self):
        class Boom(RuntimeError):
            pass

        err = det._classify(Boom("argument 'memory': failed to allocate 80709725 bytes"),
                            "open session yolo12m_animetext")
        assert "failed to allocate" in err.message
        assert "Boom" in err.message          # the class name, not just "a failure happened"

    def test_the_full_reason_is_still_in_the_details(self):
        err = det._classify(ValueError("x" * 900), "open session y")
        assert len(err.details["reason"]) > 300
        assert len(err.message) < len(err.details["reason"]) + 80


pytest.importorskip("PySide6", reason="PySide6 not installed")
from PySide6.QtWidgets import QApplication                       # noqa: E402

from animetext_studio.core.config import AppConfig               # noqa: E402
from animetext_studio.core.model_store import ModelStore         # noqa: E402
from animetext_studio.core.jobs import JobManager                # noqa: E402
from animetext_studio.core.pipeline import Pipeline, engines_from_config   # noqa: E402
from animetext_studio.gui.main_window import MainWindow          # noqa: E402


def make_window(qtbot, models_dir=None):
    config = AppConfig.default()
    if models_dir is not None:
        config.paths.models_dir = str(models_dir)
    engines = engines_from_config(config, mock=True)
    manager = JobManager(Pipeline(engines.detection, engines.ocr, config))
    window = MainWindow(manager, config, mock=True)
    qtbot.addWidget(window)
    window.show()
    QApplication.processEvents()
    return window


class TestTheFaultLineIsCopyable:
    def test_the_status_line_selects_with_mouse_and_keyboard(self, qtbot):
        from PySide6.QtCore import Qt
        window = make_window(qtbot)
        flags = window.status_label.textInteractionFlags()
        assert flags & Qt.TextInteractionFlag.TextSelectableByMouse
        assert flags & Qt.TextInteractionFlag.TextSelectableByKeyboard

    def test_a_shown_fault_stays_selectable(self, qtbot):
        from PySide6.QtCore import Qt
        window = make_window(qtbot)
        window._say("ENGINE_LOAD_FAILED: Detection backend failure at open session yolo12m")
        QApplication.processEvents()
        assert "ENGINE_LOAD_FAILED" in window.status_label.text()
        assert window.status_label.textInteractionFlags() & (
            Qt.TextInteractionFlag.TextSelectableByMouse)


class TestWeightsAreWhereTheyAreSaidToBe:
    def test_an_empty_bundle_says_so_and_names_the_cache(self, qtbot, tmp_path):
        window = make_window(qtbot, tmp_path / "no_weights_here")
        hint = window.panel.weights_hint.text()
        assert "no weights" in hint
        assert str(tmp_path / "no_weights_here") in hint
        assert "fetch_models.py" in hint
        assert window.panel.weights_hint.isVisible()

    def test_a_bundle_says_what_is_on_disk(self, qtbot, tmp_path, monkeypatch):
        # What the store reports is the store's business (it checks sizes and manifests); this
        # test is about what the window says about it.
        monkeypatch.setattr(
            ModelStore, "status",
            lambda self: {"models_dir": str(tmp_path), "exists": True,
                          "detection_bundled": ["yolo12n_animetext", "yolo12s_animetext"],
                          "offline": False})
        window = make_window(qtbot, tmp_path)
        window._describe_weights()
        text = window.panel.weights_hint.text()
        assert "2 detection variant(s) on disk" in text and str(tmp_path) in text
        assert "[!]" not in text          # weights present: this is not a warning

    def test_the_hint_text_can_be_selected(self, qtbot, tmp_path):
        from PySide6.QtCore import Qt
        window = make_window(qtbot, tmp_path / "empty")
        assert window.panel.weights_hint.textInteractionFlags() & (
            Qt.TextInteractionFlag.TextSelectableByMouse)


class TestWeightsThatAreNotWeights:
    """A 44 KB cache where 80 MB belonged must say so, not "backend failure" (D110)."""

    def test_a_git_lfs_pointer_is_named_as_one(self, tmp_path):
        f = tmp_path / "model.onnx"
        f.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:a\nsize 80709725\n")
        assert "Git LFS pointer" in det._weights_look_wrong(f)

    def test_an_empty_file_and_a_stub_are_told_apart(self, tmp_path):
        empty, stub = tmp_path / "e.onnx", tmp_path / "s.onnx"
        empty.write_bytes(b"")
        stub.write_bytes(b"\x08" * 128)
        assert "empty file" in det._weights_look_wrong(empty)
        assert "interrupted download" in det._weights_look_wrong(stub)

    def test_a_missing_file_is_a_missing_file(self, tmp_path):
        assert "no file is there at all" in det._weights_look_wrong(tmp_path / "gone.onnx")

    def test_a_real_model_passes(self, tmp_path):
        f = tmp_path / "model.onnx"
        f.write_bytes(b"\x00" * (det._MIN_WEIGHTS_BYTES + 1))
        assert det._weights_look_wrong(f) is None

    def _stale_cache(self, tmp_path, monkeypatch):
        """The operator's state, fabricated: metadata and a pointer, no weights."""
        import os
        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
        root = tmp_path / "models--deepghs--AnimeText_yolo"
        rev = "a180c191bfdb9f0e31b57e7de567e7b6bac50f84"
        (root / "snapshots" / rev / "yolo12m_animetext").mkdir(parents=True)
        (root / "blobs").mkdir(parents=True)
        (root / "blobs" / "etag999").write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
        os.symlink("../../../blobs/etag999",
                   root / "snapshots" / rev / "yolo12m_animetext" / "model.onnx")

    def test_the_diagnosis_names_the_variant_and_the_way_to_fix_it(self, tmp_path, monkeypatch):
        self._stale_cache(tmp_path, monkeypatch)
        err = det._weights_diagnosis("deepghs/AnimeText_yolo", "yolo12m_animetext")
        assert err.code.name == "DOWNLOAD_FAILED"
        assert "yolo12m_animetext" in err.message
        assert "look downloaded and are not" in err.message    # metadata says yes, disk says no
        assert "Git LFS pointer" in err.message
        assert "fetch_models.py --variants yolo12m_animetext" in err.details["hint"]

    def test_it_asks_the_disk_not_huggingface_hub(self, tmp_path, monkeypatch):
        """The library can insist the file is there; that opinion is not evidence (D111)."""
        import huggingface_hub
        self._stale_cache(tmp_path, monkeypatch)
        monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                            lambda *a, **k: str(tmp_path / "somewhere" / "model.onnx"))
        err = det._weights_diagnosis("deepghs/AnimeText_yolo", "yolo12m_animetext")
        assert err is not None and "Git LFS pointer" in err.message

    def test_nothing_cached_is_not_a_complaint_before_an_attempt(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_cache"))
        assert det._weights_diagnosis("deepghs/AnimeText_yolo", "yolo12m_animetext",
                                      missing_is_a_problem=False) is None
        after = det._weights_diagnosis("deepghs/AnimeText_yolo", "yolo12m_animetext",
                                       missing_is_a_problem=True)
        assert after is not None and "never really downloaded" in after.message

    def test_a_truncated_bundled_file_is_refused_before_onnxruntime_sees_it(
            self, tmp_path, monkeypatch):
        variant = tmp_path / "animetext-yolo" / "yolo12m_animetext"
        variant.mkdir(parents=True)
        (variant / "model.onnx").write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
        monkeypatch.setattr(det, "_import_yolo_model", lambda: OneSessionBackend)
        engine = det.DetectionEngine(models_dir=str(tmp_path))
        yolo = engine._ensure_yolo()
        from animetext_studio.core.types import StudioError
        try:
            yolo._open_model(VARIANT)
        except StudioError as exc:
            assert "bundled weights" in exc.message and "Git LFS pointer" in exc.message
        else:
            raise AssertionError("a 72-byte file was accepted as a model")
