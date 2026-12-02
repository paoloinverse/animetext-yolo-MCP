"""P16: the three answers that only matter on the second run.

A first session can be configured by hand. What counts is whether the second one opens the way
the first was left: the Save dialog offering the folder the results are in, the report warning
before a save fails rather than after, and the settings surviving a close. Each of those is a
promise about a *later* process, so each is tested here by writing the state and then reading it
back through the door that will have to honour it.
"""
from __future__ import annotations

import json
import os
from argparse import Namespace
from pathlib import Path

import pytest

from animetext_studio.core import settings as st
from animetext_studio.core.config import AppConfig, resolve_config
from animetext_studio.core.doctor import OK, WARN, Probes, run_doctor
from animetext_studio.core.results import RESULTS_DIR_ENV


def args(**over) -> Namespace:
    base = dict(config=None, model=None, iou=None, score=None, device=None, offline=None,
                min_free_vram=None, serve=False, headless=False, image=None, out=None,
                run=False, verbose=False, mock=True)
    base.update(over)
    return Namespace(**base)


@pytest.fixture(autouse=True)
def _this_files_own_folders(monkeypatch):
    """The suite sets `ANIMETEXT_RESULTS_DIR` session-wide so no stray result lands in the
    repository; here, that override would outrank the very settings under test (env beats
    config, by design), so each test gets to be its own machine. Tests that want the variable
    set it themselves, which `monkeypatch` puts back afterwards.
    """

    monkeypatch.delenv(RESULTS_DIR_ENV, raising=False)


@pytest.fixture
def here(tmp_path, monkeypatch):
    """A settings file of our own, so no test writes into anybody's home directory."""

    target = tmp_path / "nested" / "settings.json"
    monkeypatch.setenv(st.SETTINGS_ENV, str(target))
    monkeypatch.delenv(st.DISABLE_ENV, raising=False)
    return target


# ---------------------------------------------------------------------------
# remembered settings
# ---------------------------------------------------------------------------

def test_the_answers_you_typed_survive_the_close_and_come_back(here):
    cfg = AppConfig.default()
    cfg.ocr.device = "cpu"
    cfg.ocr.min_free_vram_mb = 2048
    cfg.results.save_dir = "/mnt/scan-results"
    cfg.results.autosave = False
    cfg.paths.last_image_dir = "/scans/chapter-04"

    assert st.save_settings(cfg) == here
    remembered, problem = st.load_settings()
    assert problem is None and remembered is not None

    restored = resolve_config(args(), settings=remembered)
    assert restored.ocr.device == "cpu"
    assert restored.ocr.min_free_vram_mb == 2048
    assert restored.results.save_dir == "/mnt/scan-results"
    assert restored.results.autosave is False
    assert restored.paths.last_image_dir == "/scans/chapter-04"


def test_the_remembered_file_never_holds_the_token(here):
    cfg = AppConfig.default()
    cfg.mcp.auth_token = "hf_supersecretvalue"
    st.save_settings(cfg)

    written = here.read_text(encoding="utf-8")
    assert "hf_supersecretvalue" not in written
    assert json.loads(written)["settings"]["mcp"]["auth_token"] == "<redacted>"
    # and reading it back does not turn the sentinel into a token
    remembered, _problem = st.load_settings()
    assert remembered["mcp"].get("auth_token") != "<redacted>"


def test_an_explicit_config_and_a_flag_both_outrank_memory(here):
    cfg = AppConfig.default()
    cfg.ocr.device = "cpu"
    cfg.ocr.batch_size = 3
    st.save_settings(cfg)
    remembered, _ = st.load_settings()

    named = here.parent / "chosen.json"
    named.write_text(json.dumps({"ocr": {"device": "cuda:0"}}), encoding="utf-8")
    assert resolve_config(args(config=str(named)), settings=remembered).ocr.device == "cuda:0"

    typed = resolve_config(args(device="cpu"), settings=remembered)
    assert typed.ocr.device == "cpu"                      # the flag typed for *this* run


def test_a_settings_file_that_makes_no_sense_is_reported_not_fatal(here):
    here.parent.mkdir(parents=True, exist_ok=True)
    here.write_text("{ this is not json", encoding="utf-8")
    remembered, problem = st.load_settings()
    assert remembered is None and "defaults" in problem

    here.write_text(json.dumps({"ocr": {"device": "cpu"}}), encoding="utf-8")
    assert st.load_settings()[1] is None                  # a plain document is fine


def test_the_mechanism_can_be_switched_off_and_pointed_elsewhere(here):
    cfg = AppConfig.default()
    cfg.ocr.batch_size = 7
    st.save_settings(cfg)
    assert st.load_settings()[0]["ocr"]["batch_size"] == 7

    os.environ[st.DISABLE_ENV] = "1"
    try:
        assert st.load_settings() == (None, None)
        assert st.save_settings(cfg) is None              # nothing written, nothing remembered
    finally:
        os.environ.pop(st.DISABLE_ENV, None)
    assert st.load_settings()[0]["ocr"]["batch_size"] == 7


def test_the_mock_window_remembers_nothing(here, qtbot):
    """`--gui-smoke` and the suite are not operators; they leave no settings behind."""

    from animetext_studio.core.jobs import JobManager
    from animetext_studio.core.pipeline import Pipeline, engines_from_config
    from animetext_studio.gui.main_window import MainWindow

    cfg = AppConfig.default()
    engines = engines_from_config(cfg, mock=True)
    win = MainWindow(JobManager(Pipeline(engines.detection, engines.ocr, cfg)), cfg, mock=True)
    qtbot.addWidget(win)
    win.close()
    assert not here.exists()


def test_a_real_window_remembers_what_the_panel_says(here, qtbot):
    from animetext_studio.core.jobs import JobManager
    from animetext_studio.core.pipeline import Pipeline, engines_from_config
    from animetext_studio.gui.main_window import MainWindow

    cfg = AppConfig.default()
    cfg.results.min_free_vram_mb = 1024
    engines = engines_from_config(cfg, mock=True)
    win = MainWindow(JobManager(Pipeline(engines.detection, engines.ocr, cfg)), cfg, mock=False)
    qtbot.addWidget(win)
    win.panel.min_free_spin.setValue(3456)
    win.close()

    remembered, _ = st.load_settings(path=here)
    assert remembered["ocr"]["min_free_vram_mb"] == 3456


# ---------------------------------------------------------------------------
# the doctor's look at the results folder
# ---------------------------------------------------------------------------

def probes(**over) -> Probes:
    base = dict(python_version=lambda: (3, 13, 0), dist_version=lambda name: None,
                requires=lambda name: [], module_present=lambda name: False,
                which=lambda name: None, disk_free_bytes=lambda path: 20 * 1024 ** 3,
                token_file=lambda: None, env=lambda key: None,
                font_face=lambda: (None, False), gpu_memory=lambda index: None,
                writable=lambda path: True)
    base.update(over)
    return Probes(**base)


def _results_finding(probes_, config):
    report = run_doctor(config, mock=True, probes=probes_)
    return [f for f in report.findings if f.check == "results"]


def test_the_doctor_says_where_results_go_and_that_they_can_land(tmp_path, monkeypatch):
    monkeypatch.setenv(RESULTS_DIR_ENV, str(tmp_path / "results"))
    config = AppConfig.default()
    (tmp_path / "results").mkdir()

    # the doctor reads the environment through its probes, so the fabricated machine has to
    # carry the variable too — that is the seam, and it is what makes "which one is in force"
    # a claim the test can actually check.
    seen = probes(env=lambda key: str(tmp_path / "results") if key == RESULTS_DIR_ENV else None)
    found = _results_finding(seen, config)
    assert len(found) == 1 and found[0].severity == OK
    assert found[0].data["folder"] == str(tmp_path / "results")
    assert found[0].data["from"] == "$ANIMETEXT_RESULTS_DIR"
    assert found[0].data["writable"] is True


def test_a_results_folder_that_refuses_the_write_is_warned_about(tmp_path, monkeypatch):
    monkeypatch.setenv(RESULTS_DIR_ENV, str(tmp_path / "locked"))
    (tmp_path / "locked").mkdir()
    config = AppConfig.default()

    found = _results_finding(probes(writable=lambda path: False), config)
    assert found[0].severity == WARN
    assert "cannot write" in found[0].detail
    assert "results.save_dir" in found[0].hint            # the hint names both ways out


def test_a_folder_that_does_not_exist_yet_is_not_a_problem(tmp_path, monkeypatch):
    monkeypatch.setenv(RESULTS_DIR_ENV, str(tmp_path / "created-later"))
    found = _results_finding(probes(), AppConfig.default())
    assert found[0].severity == OK and found[0].data["exists"] is False
    assert "created the first time" in found[0].detail


# ---------------------------------------------------------------------------
# the Save dialog
# ---------------------------------------------------------------------------

def test_the_save_dialog_opens_where_the_page_results_live(qtbot, tmp_path):
    from PIL import Image

    from animetext_studio.core.jobs import JobManager
    from animetext_studio.core.pipeline import Pipeline, engines_from_config
    from animetext_studio.gui.main_window import MainWindow

    pages = tmp_path / "scans"
    pages.mkdir()
    for name in ("chapter-01.png",):
        Image.new("RGB", (120, 80), "white").save(pages / name)

    cfg = AppConfig.default()
    cfg.results.save_dir = str(tmp_path / "results")
    engines = engines_from_config(cfg, mock=True)
    win = MainWindow(JobManager(Pipeline(engines.detection, engines.ocr, cfg)), cfg, mock=True)
    qtbot.addWidget(win)

    assert win.load_path(pages / "chapter-01.png")
    assert win._json_pane._start_dir == str(tmp_path / "results")

    # a pasted image belongs to no folder, so the dialog is not pointed at a guess
    assert win.load_bytes((pages / "chapter-01.png").read_bytes(), file_name="pasted.png")
    assert win._json_pane._start_dir is None

    # and an explicit Save still writes where it is told, whatever the dialog would have said
    target = tmp_path / "elsewhere.json"
    win.run_now()
    qtbot.waitUntil(lambda: win.current_result is not None, timeout=20000)
    assert win._json_pane.save_as(target) == str(target)
    assert json.loads(target.read_text(encoding="utf-8"))["schema_version"]
