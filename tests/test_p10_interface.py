"""P10 — the interface round: what a live evaluation of the shipped app found, and holds now.

Five things, each of them found by *using* the thing rather than by testing it:

* the re-read crop (`core/pipeline.py`) — proved in `tests/test_pipeline.py`, listed here only so
  the round has one home;
* the MCP endpoint line, which was clipped by the column it lived in, and which now has a row,
  a wrap, a selection and a Copy button — because its whole purpose is to be pasted elsewhere;
* the bind address and port, which were CLI-only, and a Rebind that moves a running server;
* the Hugging Face token, which was CLI-only, and which stays out of the config document;
* the dataset browser and its queue, which is the window's own list of paths and never a second
  set of hands on the engine.

Everything here runs offscreen with the mock engines; the one test that needs a real server is
marked and picks its own port.
"""
from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest

pytest.importorskip("PySide6", reason="PySide6 not installed (pip install animetext-studio[gui])")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image                                       # noqa: E402
from PySide6.QtCore import Qt                               # noqa: E402
from PySide6.QtWidgets import QApplication                  # noqa: E402

from animetext_studio.core.bind import (                    # noqa: E402
    BIND_SUGGESTIONS, is_bind_host, local_bind_addresses,
)
from animetext_studio.core.config import AppConfig          # noqa: E402
from animetext_studio.core.jobs import JobManager           # noqa: E402
from animetext_studio.core.pipeline import Pipeline, engines_from_config   # noqa: E402
from animetext_studio.core.types import ErrorCode           # noqa: E402
from animetext_studio.gui.dataset import list_images, natural_key          # noqa: E402
from animetext_studio.gui.main_window import MainWindow      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def make_window(qtbot, *, mock: bool = True):
    config = AppConfig.default()
    engines = engines_from_config(config, mock=mock)
    manager = JobManager(Pipeline(engines.detection, engines.ocr, config))
    window = MainWindow(manager, config, mock=mock)
    qtbot.addWidget(window)
    window.show()
    QApplication.processEvents()
    return window, manager


def settle(qtbot, window, manager, timeout_ms: int = 15000) -> None:
    """Spin the event loop until the GUI queue has nothing left in flight."""
    from PySide6.QtTest import QTest

    deadline = timeout_ms
    while deadline > 0 and (window._queue or manager.is_busy
                            or window._queue_current or window._queue_open):
        QTest.qWait(25)
        QApplication.processEvents()
        deadline -= 25


@pytest.fixture
def folder(tmp_path) -> Path:
    for name in ("page10.png", "page2.png", "page1.png", "notes.txt", "cover.JPG"):
        if name.endswith((".png", ".JPG")):
            Image.new("RGB", (500, 350), "white").save(tmp_path / name)
        else:
            (tmp_path / name).write_text("not an image", encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------------------
# The bind address, as a value with rules of its own
# ---------------------------------------------------------------------------

class TestBindHost:
    @pytest.mark.parametrize("value", ["127.0.0.1", "0.0.0.0", "::1", "::", "localhost",
                                       "studio.local", "[::1]", "192.168.1.20"])
    def test_everything_you_can_bind_to_is_accepted(self, value: str) -> None:
        assert is_bind_host(value), value

    @pytest.mark.parametrize("value", ["", "  ", "http://127.0.0.1:8765/mcp", "127.0.0.1:8765",
                                       "a b", "0.0.0.0/", "-host", "host.", "1.2.3.400"])
    def test_everything_else_is_refused_with_its_reason(self, value: str) -> None:
        assert not is_bind_host(value), value

    def test_discovery_never_raises_and_never_repeats_itself(self) -> None:
        found = local_bind_addresses()
        assert isinstance(found, list)
        assert len(found) == len(set(found))
        assert all(is_bind_host(a) for a in found)

    def test_the_suggestions_lead_with_the_safe_one(self) -> None:
        assert BIND_SUGGESTIONS[0] == "127.0.0.1"
        assert "0.0.0.0" in BIND_SUGGESTIONS


# ---------------------------------------------------------------------------
# The endpoint line: readable, selectable, copyable
# ---------------------------------------------------------------------------

class TestEndpointLine:
    def test_the_line_gets_its_own_row_and_wraps_instead_of_clipping(self, qtbot) -> None:
        window, _ = make_window(qtbot)
        badge = window.controls.mcp_badge
        badge.setText("MCP: http://127.0.0.1:8765/mcp  [auth]  [!]")
        QApplication.processEvents()
        assert badge.wordWrap(), "a URL that does not fit must wrap, not be cut"
        flags = badge.textInteractionFlags()
        assert flags & Qt.TextInteractionFlag.TextSelectableByMouse
        needed = badge.fontMetrics().horizontalAdvance(badge.text())
        assert badge.width() >= needed, (
            f"the endpoint line has {badge.width()} px for {needed} px of text")

    def test_copy_puts_the_live_address_on_the_clipboard(self, qtbot) -> None:
        window, _ = make_window(qtbot)
        assert not window.controls.mcp_copy_button.isEnabled(), "nothing to copy yet"
        window.controls.set_mcp_status("MCP: http://127.0.0.1:9999/mcp  [auth]")
        assert window.controls.mcp_copy_button.isEnabled()
        window.controls.mcp_copy_button.click()
        assert QApplication.clipboard().text() == "http://127.0.0.1:9999/mcp"
        assert "Copied" in window.status_label.text()

    def test_the_old_badge_contract_still_holds(self, qtbot) -> None:
        """`set_mcp_status` is the P7 door; moving the line must not move the API."""
        window, _ = make_window(qtbot)
        assert window.controls.mcp_badge.text() == "MCP: off"
        window.controls.set_mcp_status("MCP :8765")
        assert window.controls.mcp_badge.text() == "MCP :8765"


# ---------------------------------------------------------------------------
# The bind fields, and a server that moves
# ---------------------------------------------------------------------------

class TestBindFields:
    def test_the_fields_come_up_with_the_config(self, qtbot) -> None:
        config = AppConfig.default()
        config.mcp.host, config.mcp.port = "192.168.1.20", 9100
        window, _ = make_window(qtbot)
        window.set_config(config)
        assert window.controls.mcp_bind_values() == ("192.168.1.20", 9100)

    def test_editing_the_fields_says_what_is_not_applied_yet(self, qtbot) -> None:
        window, _ = make_window(qtbot)
        window.controls.set_mcp_status("MCP: http://127.0.0.1:8765/mcp")
        window.controls.set_mcp_bind("127.0.0.1", 9000)
        hint = window.controls.mcp_bind_hint.text()
        assert "8765" in hint and "9000" in hint and "Rebind" in hint
        window.controls.set_mcp_bind("127.0.0.1", 8765)
        assert window.controls.mcp_bind_hint.text() == "", "agreement is silence"

    def test_an_address_that_cannot_be_bound_is_refused_before_anything_moves(self, qtbot) -> None:
        window, _ = make_window(qtbot)
        assert window.apply_mcp_bind("http://127.0.0.1:8765", 8765) is False
        assert "INVALID_ARGUMENT" in window.status_label.text()

    def test_without_a_server_the_bind_is_remembered_and_said_so(self, qtbot) -> None:
        window, _ = make_window(qtbot)
        assert window.apply_mcp_bind("0.0.0.0", 9200) is True
        assert (window.config.mcp.host, window.config.mcp.port) == ("0.0.0.0", 9200)
        assert "next start" in window.status_label.text()


class TestTheAgentToolsetSwitch:
    """`simple` hides the operator tools from a session; the panel must be able to ask for it.

    The reason it is a control at all: an agent that meets twenty-one tools spends its context
    choosing between them, and a README section about `mcp.profile` is not something an operator
    finds at the moment they need it.
    """

    def test_both_toolsets_are_offered_and_the_default_is_unchanged(self, qtbot) -> None:
        window, _ = make_window(qtbot)
        assert window.controls.mcp_profile_value() == "full", "nobody's server changes by itself"
        window.controls.set_mcp_profile("simple")
        assert window.controls.mcp_profile_value() == "simple"

    def test_a_config_document_fills_the_field(self, qtbot) -> None:
        config = AppConfig.default()
        config.mcp.profile = "simple"
        window, _ = make_window(qtbot)
        window.set_config(config)
        assert window.controls.mcp_profile_value() == "simple"

    def test_filling_the_field_is_not_applying_it(self, qtbot) -> None:
        window, _ = make_window(qtbot)
        seen = []
        window.controls.mcp_profile_requested.connect(seen.append)
        window.controls.set_mcp_profile("simple")
        assert seen == [], "a config load must not restart anybody's server"
        window.controls.mcp_profile_button.click()
        assert seen == ["simple"]

    def test_without_a_server_the_toolset_is_remembered_and_said_so(self, qtbot) -> None:
        window, _ = make_window(qtbot)
        assert window.apply_mcp_profile("simple") is True
        assert window.config.mcp.profile == "simple"
        assert "next start" in window.status_label.text()

    def test_a_toolset_that_does_not_exist_is_refused_before_anything_moves(self, qtbot) -> None:
        window, _ = make_window(qtbot)
        assert window.apply_mcp_profile("tiny") is False
        assert window.config.mcp.profile == "full"
        assert "INVALID_ARGUMENT" in window.status_label.text()


@pytest.mark.timeout(120)
class TestRebindALiveServer:
    def test_rebind_moves_the_server_the_badge_and_the_config(self, qtbot) -> None:
        pytest.importorskip("mcp", reason="the MCP extra is not installed")
        from animetext_studio.gui.app import build_service, start_mcp

        window, manager = make_window(qtbot)
        # Never the default port: whoever runs the suite may well have the app open, and this
        # test is about a socket somebody else is already holding.
        window.config.mcp.port = free_port()
        service = build_service(manager, window.config, mock=True, window=window)
        server, info = start_mcp(service, window.config, window=window)
        window.mcp_service, window.mcp_server = service, server
        first = int(info["port"])
        try:
            target = free_port()
            assert window.apply_mcp_bind("127.0.0.1", target) is True
            QApplication.processEvents()
            assert window.mcp_server.info()["port"] == target
            assert window.config.mcp.port == target
            assert service.snapshot()["mcp"]["url"].endswith(f":{target}/mcp")
            assert f":{target}/mcp" in window.controls.mcp_badge.text()
            assert "reconnect" in window.status_label.text()
        finally:
            window.mcp_server.stop()

    def test_a_bind_that_fails_leaves_the_working_one_in_place(self, qtbot) -> None:
        pytest.importorskip("mcp", reason="the MCP extra is not installed")
        from animetext_studio.gui.app import build_service, start_mcp

        window, manager = make_window(qtbot)
        window.config.mcp.port = free_port()          # same reason as the test above
        service = build_service(manager, window.config, mock=True, window=window)
        server, info = start_mcp(service, window.config, window=window)
        window.mcp_service, window.mcp_server = service, server
        working = int(info["port"])
        squatter = socket.socket()
        squatter.bind(("127.0.0.1", 0))
        squatter.listen(1)
        taken = int(squatter.getsockname()[1])
        try:
            assert window.apply_mcp_bind("127.0.0.1", taken) is False
            assert window.mcp_server.info()["port"] == working, "the old bind must survive"
            assert window.config.mcp.port == working, "the config must describe the live server"
            assert "could not bind" in window.status_label.text()
            assert window.controls.mcp_bind_values()[1] == working, "the fields follow the truth"
        finally:
            squatter.close()
            window.mcp_server.stop()


# ---------------------------------------------------------------------------
# The HF token field
# ---------------------------------------------------------------------------

class TestHfTokenField:
    def test_the_field_hides_what_you_type_and_shows_it_when_asked(self, qtbot) -> None:
        window, _ = make_window(qtbot)
        edit = window.controls.hf_token_edit
        assert edit.echoMode() != edit.EchoMode.Normal
        window.controls.hf_token_show_check.setChecked(True)
        assert edit.echoMode() == edit.EchoMode.Normal

    def test_the_token_reaches_the_engine_and_nowhere_else(self, qtbot) -> None:
        window, manager = make_window(qtbot)
        window.controls.hf_token_edit.setText("typed-token-value")
        assert window.apply_hf_token(window.controls.hf_token_value()) is True
        assert manager.detection.hf_token == "typed-token-value"
        document = window.config.to_json()
        assert "typed-token-value" not in document, "D11: the token is not a config field"
        assert "typed-token-value" not in window.controls.hf_token_status.text()
        assert "typed-token-value" not in window.status_label.text()

    def test_an_empty_token_forgets_it(self, qtbot) -> None:
        window, manager = make_window(qtbot)
        window.apply_hf_token("first")
        assert window.apply_hf_token("") is True
        assert manager.detection.hf_token is None
        assert "cleared" in window.status_label.text()

    def test_the_engine_reports_the_token_without_ever_returning_it_in_status(self) -> None:
        from animetext_studio.engines.base import FakeDetectionEngine

        engine = FakeDetectionEngine()
        assert engine.set_hf_token("abc123") is True
        assert engine.hf_token == "abc123"
        assert "abc123" not in repr(engine.status())
        assert engine.set_hf_token("   ") is True and engine.hf_token is None


# ---------------------------------------------------------------------------
# The dataset browser and the queue
# ---------------------------------------------------------------------------

class TestDatasetBrowser:
    def test_a_folder_lists_images_in_the_order_they_were_drawn(self, folder) -> None:
        names = [p.name for p in list_images(folder)]
        assert names == ["cover.JPG", "page1.png", "page2.png", "page10.png"], names
        assert natural_key("page10.png") > natural_key("page2.png")

    def test_a_missing_folder_lists_nothing_instead_of_raising(self, tmp_path) -> None:
        assert list_images(tmp_path / "nope") == []

    def test_clicking_a_name_displays_that_file(self, qtbot, folder) -> None:
        window, _ = make_window(qtbot)
        assert window.open_dataset_folder(folder) is True
        dock = window.dataset_dock
        assert dock.entry_count() == 4
        row = next(i for i in range(dock.list.count())
                   if dock.list.item(i).text().endswith("page2.png"))
        dock.list.setCurrentRow(row)
        dock._clicked(dock.list.item(row))
        assert window.image_info.file_name == "page2.png"

    def test_a_click_while_a_job_runs_refuses_to_swap_the_page_underneath_it(self, qtbot,
                                                                             folder) -> None:
        window, manager = make_window(qtbot)
        window.open_dataset_folder(folder)
        window.load_path(folder / "page1.png")
        manager.start_file(str(folder / "page1.png"))
        shown = window.image_info.file_name
        assert window.show_dataset_entry(str(folder / "page10.png")) is False
        assert window.image_info.file_name == shown, "the page a job is reading must not move"
        assert "running" in window.status_label.text().lower()
        manager.wait(15)

    def test_queued_files_are_processed_one_after_another(self, qtbot, folder) -> None:
        window, manager = make_window(qtbot)
        window.open_dataset_folder(folder)
        paths = [str(folder / n) for n in ("page1.png", "page2.png", "page10.png")]
        assert window.queue_paths(paths) == 3
        settle(qtbot, window, manager)
        assert window._queue_done == 3 and window._queue_failed == 0
        assert "batch finished" in window.status_label.text()
        marks = [dock_text for dock_text in
                 (window.dataset_dock.list.item(i).text()
                  for i in range(window.dataset_dock.list.count()))]
        assert sum(1 for m in marks if m.startswith("\u2713")) == 3

    def test_one_unreadable_page_does_not_stop_the_batch(self, qtbot, folder) -> None:
        (folder / "broken.png").write_bytes(b"not a png")
        window, manager = make_window(qtbot)
        window.open_dataset_folder(folder)
        window.queue_paths([str(folder / n) for n in ("page1.png", "broken.png", "page2.png")])
        settle(qtbot, window, manager)
        assert window._queue_done == 2 and window._queue_failed == 1
        texts = [window.dataset_dock.list.item(i).text()
                 for i in range(window.dataset_dock.list.count())]
        assert any(t.startswith("\u2717") for t in texts), texts

    def test_someone_else_holding_the_engine_makes_the_batch_wait(self, qtbot, folder) -> None:
        """The machine is single-flight (D43): the batch queues *itself* behind an incumbent.

        The incumbent here is a job started straight on the manager, which is what an MCP
        `run_pipeline` looks like from the window's side. The batch neither errors nor drops the
        page: it waits for the slot, and the incumbent is untouched.
        """
        window, manager = make_window(qtbot)
        window.open_dataset_folder(folder)
        manager.start_file(str(folder / "page2.png"))       # the engine is spoken for
        window.queue_paths([str(folder / "page1.png")])
        assert window._queue or window._queue_current       # queued, not lost
        settle(qtbot, window, manager)
        assert not window._queue and not window._queue_current
        assert window._queue_done == 1 and window._queue_failed == 0
        assert window.image_info.file_name == "page1.png"   # the batch had the last word

    def test_cancel_clears_the_queue_and_stop_drops_what_has_not_started(self, qtbot,
                                                                         folder) -> None:
        window, _manager = make_window(qtbot)
        window.open_dataset_folder(folder)
        paths = [str(folder / n) for n in ("page1.png", "page2.png", "page10.png")]
        window.queue_paths(paths)
        dropped = window.stop_queue()
        assert dropped >= 0 and not window._queue
        assert "queue" in window.status_label.text().lower()

    def test_the_browser_is_a_dock_the_toolbar_can_open_and_close(self, qtbot, folder) -> None:
        window, _ = make_window(qtbot)
        assert window.dataset_dock is not None
        window.open_dataset_folder(folder)
        assert window.dataset_dock.isVisible()
        window._dataset_button_pressed(True)
        assert not window.dataset_dock.isVisible()
        window._dataset_button_pressed(False)
        assert window.dataset_dock.isVisible()


# ---------------------------------------------------------------------------
# The padding fix, from the door the user stands at
# ---------------------------------------------------------------------------

class TestReocrCropIsTheStoredBox:
    def test_the_re_read_of_a_whole_page_at_unchanged_settings_changes_nothing(self,
                                                                              tmp_path) -> None:
        config = AppConfig.default()
        config.ocr.crop_padding_px = 8
        engines = engines_from_config(config, mock=True)
        pipeline = Pipeline(engines.detection, engines.ocr, config)
        page = ROOT / "examples" / "sample_page.png"
        from animetext_studio.core.imaging import load_image

        image, info = load_image(page)
        first = pipeline.run(image, info=info)
        again = pipeline.reocr_blocks(image, first, [b.id for b in first.blocks], info=info)
        assert [b.text for b in again.blocks] == [b.text for b in first.blocks]
        assert [b.bbox for b in again.blocks] == [b.bbox for b in first.blocks]


class TestPortZeroIsAnyFreePort:
    """`--mcp-port 0` is documented in three places as "the OS picks" — so it has to work.

    It used not to: the CLI validator and the config validator both rejected 0, which turned the
    README's own escape from a taken port into a usage error. The server has always honoured 0
    (and reported the port it got); the doors in front of it did not accept it.
    """

    def test_the_cli_accepts_zero_and_says_what_it_means(self):
        from animetext_studio.core.cli import build_parser, parse_args

        args = parse_args(["--mcp-port", "0"])
        assert args.mcp_port == 0
        help_text = build_parser().format_help()
        assert "any free port" in help_text or "0" in help_text

    def test_zero_validates_and_the_server_reports_the_port_it_got(self):
        pytest.importorskip("mcp")
        from animetext_studio.core.config import validate_config_dict
        from animetext_studio.mcp.server import StudioServer

        cfg = AppConfig.default()
        cfg.mcp.port = 0
        cfg.mcp.host = "127.0.0.1"
        errors, _warnings = validate_config_dict(cfg.to_dict())
        assert not [e for e in errors if e["path"] == "mcp.port"], \
            f"port 0 must be a valid config: {errors}"
        from animetext_studio.mcp.service import StudioService

        engines = engines_from_config(cfg, mock=True)
        manager = JobManager(Pipeline(engines.detection, engines.ocr, cfg))
        server = StudioServer(StudioService(manager, cfg, mock=True), cfg.mcp)
        info = server.start(timeout=20.0)
        try:
            assert info["running"] and int(info["port"]) > 0, "port 0 must resolve to a real port"
            assert f":{info['port']}" in info["url"]
        finally:
            server.stop()

    def test_the_panel_offers_zero_as_a_port(self, qtbot):
        panel = make_window(qtbot)[0].controls
        panel.mcp_port_spin.setValue(0)
        assert panel.mcp_bind_values()[1] == 0
        assert "free port" in panel.mcp_port_spin.lineEdit().text()
