"""P18 — one button for "download every model", and it is honest about what it can do.

The button is greyed without a token (the detection repo is gated), asks the hub once whether the
token is accepted before spending a request per file, and then hands the work to the gate, which
is the only component that talks to the hub and the only one that decides what is already on disk.
These tests hold the panel contract, the request the window makes, and the two refusals.
"""
from __future__ import annotations

import pytest

from animetext_studio.core import weights_gate as wg
from animetext_studio.core.config import KNOWN_MODELS, AppConfig
from animetext_studio.core.jobs import JobManager
from animetext_studio.core.pipeline import Pipeline, engines_from_config
from animetext_studio.gui.main_window import MainWindow

TOKEN = "hf_" + "test" * 6      # assembled, not written out: a literal would look like a
                                 # real token to tests/test_p8_qa's own leak scan (and did)


@pytest.fixture(autouse=True)
def _no_autosave(monkeypatch):
    from animetext_studio.core.config import ResultsConfig

    monkeypatch.setattr(ResultsConfig, "autosave", False)


def make_window(qtbot, monkeypatch, *, token=None):
    monkeypatch.setattr(wg.hf_token, "find_token",
                        lambda *a, **k: (token, "argument") if token else (None, None))
    cfg = AppConfig.default()
    engines = engines_from_config(cfg, mock=True)
    window = MainWindow(JobManager(Pipeline(engines.detection, engines.ocr, cfg)), cfg, mock=True)
    qtbot.addWidget(window)
    window.show()
    return window


def settle(window, qtbot) -> None:
    qtbot.waitUntil(lambda: not getattr(window, "_downloading_all", False), timeout=15000)


def ready_report(variants):
    report = wg.Report(variants=tuple(variants), with_ocr=True, ocr_state="ready")
    for variant in variants:
        report.states[variant] = wg.READY
        report.files.append(wg.FileVerdict(variant, f"{variant}/model.onnx", "complete",
                                           where=wg.CACHE))
    return report


class TestTheButton:
    def test_greyed_without_a_token(self, qtbot, monkeypatch):
        window = make_window(qtbot, monkeypatch, token=None)
        assert window.panel.download_all_button.isEnabled() is False
        assert window.panel.download_all_button.text() == "Download all models from HF"
        window.close()

    def test_enabled_once_a_token_is_handed_over(self, qtbot, monkeypatch):
        window = make_window(qtbot, monkeypatch, token=None)
        assert window.apply_hf_token(TOKEN) is True
        assert window.panel.download_all_button.isEnabled() is True
        assert window.apply_hf_token("") is True            # cleared again
        assert window.panel.download_all_button.isEnabled() is False
        window.close()

    def test_the_button_sits_at_the_top_of_the_detection_block(self, qtbot, monkeypatch):
        """It is the first thing under the group's title, before the model picker (P18)."""
        window = make_window(qtbot, monkeypatch, token=None)
        layout = window.panel.download_all_button.parentWidget().layout()
        first = layout.itemAt(0).widget()
        assert first is window.panel.download_all_button
        window.close()


class TestTheDownload:
    def test_it_asks_the_gate_for_everything_and_nothing_less(self, qtbot, monkeypatch):
        window = make_window(qtbot, monkeypatch, token=None)
        seen: dict = {}
        monkeypatch.setattr(wg, "verify_token", lambda tok, **k: {"ok": True})

        def fake_ensure(variants=None, **kwargs):
            seen["variants"] = list(variants or [])
            seen.update(kwargs)
            return ready_report(seen["variants"])

        monkeypatch.setattr(wg, "ensure_weights", fake_ensure)
        window.apply_hf_token(TOKEN)
        assert window.download_all_models() is True
        settle(window, qtbot)

        assert seen["variants"] == list(KNOWN_MODELS)      # every detection variant
        assert seen["fetch"] is True and seen["fetch_ocr"] is True
        assert seen["with_ocr"] is True and seen["finish_partial"] is True
        assert seen["token"] == TOKEN
        assert window.panel.download_all_button.isEnabled() is True   # busy flag released
        window.close()

    def test_a_refused_token_costs_one_request_not_one_per_file(self, qtbot, monkeypatch):
        window = make_window(qtbot, monkeypatch, token=None)
        monkeypatch.setattr(wg, "verify_token", lambda tok, **k: {"ok": False, "reason": "401"})
        monkeypatch.setattr(wg, "ensure_weights",
                            lambda *a, **k: pytest.fail("downloads started with a refused token"))
        window.apply_hf_token(TOKEN)
        assert window.download_all_models() is True
        settle(window, qtbot)
        assert "token" in window.status_label.text().lower()
        window.close()

    def test_no_token_means_no_request_at_all(self, qtbot, monkeypatch):
        window = make_window(qtbot, monkeypatch, token=None)
        monkeypatch.setattr(wg, "ensure_weights",
                            lambda *a, **k: pytest.fail("a download ran without a token"))
        assert window.download_all_models() is False
        assert "token" in window.status_label.text().lower()
        window.close()
