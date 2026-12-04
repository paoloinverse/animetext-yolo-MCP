"""P17.6 — a remote call writes a file only when that call says so, and never flips the switch.

Two halves of one consent model. The operator's defaults decide *where* and *how* a result is
written (`results.save_dir`, `filename_format`, `overwrite`); an agent's `save: true` decides
*whether* this one call writes; and `results.autosave` — the switch that makes every GUI run write
— is refused at the MCP edge, because an agent that can turn it on can fill somebody's disk with
files that were never asked for.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from animetext_studio.core.config import AppConfig
from animetext_studio.core.jobs import JobManager
from animetext_studio.core.pipeline import Pipeline, engines_from_config
from animetext_studio.core.results import ResultStore
from animetext_studio.core.types import ErrorCode, StudioError
from animetext_studio.mcp.service import StudioService
from animetext_studio.mcp.tools import _refuse_privileged


@pytest.fixture()
def page(tmp_path):
    path = tmp_path / "page-01.png"
    Image.new("RGB", (80, 60), "white").save(path)
    return path


@pytest.fixture(autouse=True)
def _results_go_where_the_test_says(monkeypatch):
    """`tests/conftest.py` points ANIMETEXT_RESULTS_DIR at a temp folder so no stray window can
    write into the repository. These tests assert on the policy path, so the redirect is theirs
    to drop; the one test that is *about* the variable sets it again explicitly.
    """
    monkeypatch.delenv("ANIMETEXT_RESULTS_DIR", raising=False)


def make_service(tmp_path, **results):
    cfg = AppConfig.default()
    cfg.results.save_dir = str(tmp_path / "results")      # never somebody's real folder
    for key, value in results.items():
        setattr(cfg.results, key, value)
    engines = engines_from_config(cfg, mock=True)
    manager = JobManager(Pipeline(engines.detection, engines.ocr, cfg))
    return StudioService(manager, cfg, mock=True), cfg, manager


def analyse(service, manager, path):
    service.load_image(path=str(path))
    manager.start_file(str(path))
    progress = manager.wait(timeout=30)
    assert progress.state.value == "done", progress
    return service.result


class TestTheSwitchIsPrivileged:
    def test_an_agent_may_not_turn_on_autosave(self):
        with pytest.raises(StudioError) as caught:
            _refuse_privileged({"results": {"autosave": True}}, source="set_config")
        assert caught.value.code is ErrorCode.INVALID_CONFIG
        assert "results.autosave" in caught.value.details["refused"]
        assert "save: true" in caught.value.details["where"]["results.autosave"]

    def test_the_dotted_spelling_is_refused_too(self):
        with pytest.raises(StudioError):
            _refuse_privileged({"results.autosave": True}, source="set_config")

    def test_other_results_keys_still_travel(self):
        _refuse_privileged({"results": {"filename_format": "{stem}"}}, source="set_config")


class TestSaveOnTheService:
    def test_the_result_lands_where_the_policy_says_and_is_returned(self, page, tmp_path):
        service, cfg, manager = make_service(tmp_path)
        analyse(service, manager, page)
        written = service.save_page_result()
        assert Path(written["saved_to"]).is_file()
        assert Path(written["saved_to"]).parent == tmp_path / "results"
        assert json.loads(Path(written["saved_to"]).read_text())["block_count"] >= 1

    def test_a_second_save_replaces_our_own_file(self, page, tmp_path):
        service, _cfg, manager = make_service(tmp_path)
        analyse(service, manager, page)
        first = service.save_page_result()
        again = service.save_page_result()
        assert again["saved_to"] == first["saved_to"]
        assert again["action"] == "replaced"

    def test_a_file_we_did_not_write_is_kept_beside_the_new_one(self, page, tmp_path):
        service, _cfg, manager = make_service(tmp_path)
        analyse(service, manager, page)
        target = ResultStore(service.config.results).target_for(page)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('{"note": "not ours"}', encoding="utf-8")
        written = service.save_page_result()
        assert written["action"] == "kept both"
        assert target.read_text(encoding="utf-8") == '{"note": "not ours"}'
        assert written["saved_to"] != str(target)

    def test_a_page_with_no_path_is_named_from_its_document(self, page, tmp_path, monkeypatch):
        share = tmp_path / "share"
        monkeypatch.setenv("ANIMETEXT_RESULTS_DIR", str(share))
        service, _cfg, manager = make_service(tmp_path)
        analyse(service, manager, page)
        service._page_path = ""                            # as if loaded from base64
        written = service.save_page_result()
        assert Path(written["saved_to"]).parent == share
        assert Path(written["saved_to"]).name == "page-01.json"

    def test_nothing_analysed_is_a_structured_refusal(self, tmp_path):
        service, _cfg, _manager = make_service(tmp_path)
        with pytest.raises(StudioError) as caught:
            service.save_page_result()
        assert caught.value.code is ErrorCode.NO_IMAGE


class TestTheWireContract:
    """The published catalog is what an agent reads; it has to carry the new surface."""

    @staticmethod
    def _catalog():
        root = Path(__file__).resolve().parent.parent
        return json.loads((root / "animetext_studio" / "schemas" / "mcp-tools.json")
                          .read_text(encoding="utf-8"))

    def _tool(self, name):
        for tool in self._catalog()["tools"]:
            if tool["name"] == name:
                return tool
        raise AssertionError(f"{name} is not in the published catalog")

    @pytest.mark.parametrize("tool", ["run_pipeline", "reocr_blocks"])
    def test_both_running_tools_take_save_and_answer_with_saved_to(self, tool):
        entry = self._tool(tool)
        assert "save" in entry["inputSchema"]["properties"]
        assert entry["inputSchema"]["properties"]["save"]["default"] is False
        assert "saved_to" in entry["outputSchema"]["properties"]

    def test_save_is_not_a_required_argument(self):
        for tool in ("run_pipeline", "reocr_blocks"):
            assert "save" not in self._tool(tool)["inputSchema"].get("required", [])
