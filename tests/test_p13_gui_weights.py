"""The weights gate as the operator meets it: on a plain launch, in the window (P13.1).

`gui/app.py` calls `start_weights_check()` on every GUI start, so these tests hold the two
promises that call makes. The window has to come up whatever the disk says -- a missing
80 MB weight file is a message, not a crash, and not a frozen UI. And the verdict has to
arrive as something the operator can act on: the gate's one next step, rendered by the panel
as a link, with the help it needs (a *read* token, and the access request granted) attached to
the offer rather than buried in a log nobody opens.
"""

from __future__ import annotations

import pytest

from animetext_studio.core import weights_gate as wg
from animetext_studio.core.config import AppConfig
from animetext_studio.core.jobs import JobManager
from animetext_studio.core.pipeline import Pipeline, engines_from_config
from animetext_studio.gui.main_window import MainWindow


def _window(tmp_path, monkeypatch, *, token=None, offline=False, download=None):
    """A window on a machine with no weights anywhere: the ordinary first launch."""

    monkeypatch.setattr(wg.hf_token, "find_token",
                        lambda *a, **k: (token, "argument") if token else (None, None))
    monkeypatch.setattr(wg.hf_cache, "hub_reachable", lambda *a, **k: not offline)
    # The network is not in a unit test. `_download` is the gate's one seam, so it is both
    # recorder and stopper here: every attempt is logged, and nothing reaches the hub. The
    # no-token tests then assert the log is *empty*, which is the promise that matters.
    calls: list[dict] = []

    def _seam(repo_id, filename, tok, cache_dir, progress, local_dir=None):
        calls.append({"repo": repo_id, "file": filename, "token": tok,
                      "local_dir": local_dir})
        if download is not None:
            return download(repo_id, filename, tok, cache_dir, progress, local_dir=local_dir)
        raise RuntimeError("no network in a unit test")

    monkeypatch.setattr(wg, "_download", _seam)

    cfg = AppConfig.default()
    bundle = tmp_path / "empty-bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    cfg.paths.models_dir = str(bundle)          # a clone: neither weights nor manifest
    cfg.detection.model = "yolo12l_animetext"
    cfg.paths.offline = offline
    cfg.paths.weights_local = ""
    engines = engines_from_config(cfg, mock=True)
    window = MainWindow(JobManager(Pipeline(engines.detection, engines.ocr, cfg)), cfg)
    window.show()
    window._download_calls = calls
    return window


def _settled(window, qtbot):
    """Wait for the worker thread to have reported through the signal (never sleep on it)."""

    qtbot.waitUntil(lambda: not getattr(window, "_weights_checking", True), timeout=30000)


class TestTheLaunchPath:
    def test_the_window_opens_and_asks_for_the_token_it_cannot_do_without(
            self, qtbot, tmp_path, monkeypatch):
        window = _window(tmp_path, monkeypatch)
        assert window.start_weights_check() is True
        _settled(window, qtbot)

        assert window._download_calls == [], window._download_calls
        status = window.status_label.text()
        assert "cannot run a job" in status, status
        hint = window.panel.weights_hint.text()
        assert "token" in hint.lower(), hint
        # The offer is a link the panel turns back into an action, not a sentence to copy out.
        assert "href=" in hint, hint
        window.close()

    def test_clicking_the_offer_names_the_kind_of_token_and_moves_the_cursor(
            self, qtbot, tmp_path, monkeypatch):
        window = _window(tmp_path, monkeypatch)
        window.start_weights_check()
        _settled(window, qtbot)

        window._on_weights_action("token")
        status = window.status_label.text()
        assert "read" in status, status                              # which token, as asked
        assert "huggingface.co/settings/tokens" in status, status
        assert window.panel.hf_token_edit.isEnabled()
        window.close()

    def test_a_check_is_not_started_twice_by_a_relaunch(self, qtbot, tmp_path, monkeypatch):
        window = _window(tmp_path, monkeypatch)
        assert window.start_weights_check() is True
        assert window.start_weights_check() is False
        _settled(window, qtbot)
        window.close()

    def test_offline_says_offline_and_offers_nothing(self, qtbot, tmp_path, monkeypatch):
        window = _window(tmp_path, monkeypatch, offline=True)
        window.start_weights_check()
        _settled(window, qtbot)

        assert window._download_calls == [], window._download_calls
        assert "cannot run a job" in window.status_label.text()
        hint = window.panel.weights_hint.text()
        assert "href=" not in hint, hint          # nothing to offer while there is no network
        assert "offline" in hint.lower() or "offline" in window.status_label.text().lower()
        window.close()

    def test_a_token_typed_into_the_panel_rechecks_against_the_disk(
            self, qtbot, tmp_path, monkeypatch):
        """D11 stands: a typed token is used for the check and never written to config."""

        window = _window(tmp_path, monkeypatch, token="hf_readtoken",
                         download=lambda *a, **k: None)
        window.panel.hf_token_requested.emit("hf_readtoken")
        _settled(window, qtbot)

        assert window._weights_token == "hf_readtoken"
        # With a token in hand an absent weight is now worth asking for: exactly one attempt.
        assert [c["token"] for c in window._download_calls] == ["hf_readtoken"], \
            window._download_calls
        assert window._download_calls[0]["file"] == "yolo12l_animetext/model.onnx"
        assert "hf_readtoken" not in window._config.to_json()
        window.close()

    def test_a_missing_ocr_snapshot_is_offered_when_detection_is_ready(
            self, qtbot, tmp_path, monkeypatch):
        """P17.2: saying "ready" about half a job would be a lie, and the other half gets an offer.

        Detection can be complete while the OCR snapshot is absent — the state a fresh clone is in
        after the gate fetched the gated weights. The hint must name that gap and carry the fetch
        link, instead of the early return that used to stop at "detection weights ready".
        """
        window = _window(tmp_path, monkeypatch)
        report = wg.Report(variants=("yolo12l_animetext",), with_ocr=True)
        report.states["yolo12l_animetext"] = wg.READY
        report.files.append(wg.FileVerdict("yolo12l_animetext", "model.onnx",
                                          "complete", where=wg.BUNDLE))
        report.ocr_state = "missing"
        report.ocr_note = "not on this machine; the first page downloads it (public repo)"
        report.ocr_fixable = True

        window._on_weights_check(report)
        hint = window.panel.weights_hint.text()
        assert "ocr" in hint.lower(), hint
        assert "href=" in hint, hint                     # the offer, not a sentence to retype
        assert wg.gui_action_for(report) == ("fetch the OCR weights", "ocr-fetch")
        window.close()
