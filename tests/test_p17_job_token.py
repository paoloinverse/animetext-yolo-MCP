"""P17.1 — the credential the operator gave reaches the job, and leaves with it.

The panel's HF field and ``HF_token.txt`` reached the weights gate and stopped there. A job's
mid-run hub call (an online OCR load, a variant outside the bundle) went through ``transformers``,
which authenticates from ``$HF_TOKEN`` / ``HUGGING_FACE_TOKEN`` and nowhere else — so the operator's
token was present in the app and invisible to the library that needed it. These tests hold both
halves: the environment carries the token *during* the job, and nothing about it survives the job.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from animetext_studio.core.config import AppConfig
from animetext_studio.core.hf_token import hub_env
from animetext_studio.core.jobs import JobManager
from animetext_studio.core.types import JobState

NAMES = ("HF_TOKEN", "HUGGING_FACE_TOKEN")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Start every test from "the shell has no token", whatever the machine has exported."""
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    yield


class TestHubEnv:
    def test_a_token_is_exported_under_both_names_and_removed_after(self):
        with hub_env("hf_testtoken"):
            assert os.environ["HF_TOKEN"] == "hf_testtoken"
            assert os.environ["HUGGING_FACE_TOKEN"] == "hf_testtoken"
        for name in NAMES:
            assert name not in os.environ

    def test_a_previous_value_is_restored_not_merely_cleared(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_outer")
        with hub_env("hf_inner"):
            assert os.environ["HF_TOKEN"] == "hf_inner"
        assert os.environ["HF_TOKEN"] == "hf_outer"

    def test_no_token_adds_nothing(self):
        with hub_env(None):
            for name in NAMES:
                assert name not in os.environ

    def test_an_exception_still_restores_the_environment(self):
        with pytest.raises(RuntimeError):
            with hub_env("hf_testtoken"):
                raise RuntimeError("boom")
        for name in NAMES:
            assert name not in os.environ


class FakePipeline:
    """Exactly what `JobManager` touches, plus a `run` that records the environment it saw."""

    def __init__(self, token=None, offline=False):
        self.config = AppConfig.default()
        self.config.paths.offline = offline
        self.detection = SimpleNamespace(hf_token=token)
        self.ocr = SimpleNamespace()
        self.seen: list[tuple[str | None, str | None]] = []

    def run(self, image, *, cancel_event=None, progress=None, **kwargs):
        self.seen.append((os.environ.get("HF_TOKEN"), os.environ.get("HUGGING_FACE_TOKEN")))
        return SimpleNamespace(block_count=0)


def run_once(pipeline) -> JobState:
    manager = JobManager(pipeline)
    manager.start(object())
    return manager.wait(timeout=15).state


class TestTheJob:
    def test_the_panel_token_is_visible_inside_the_job_and_gone_after(self):
        pipeline = FakePipeline(token="hf_from_panel")
        assert run_once(pipeline) is JobState.DONE
        assert pipeline.seen == [("hf_from_panel", "hf_from_panel")]
        for name in NAMES:
            assert name not in os.environ

    def test_a_discovered_token_is_used_when_the_panel_gave_none(self, monkeypatch):
        monkeypatch.setattr("animetext_studio.core.jobs.find_token",
                            lambda *a, **k: ("hf_from_file", "local token file"))
        pipeline = FakePipeline(token=None)
        run_once(pipeline)
        assert pipeline.seen == [("hf_from_file", "hf_from_file")]

    def test_a_job_with_no_token_anywhere_sets_nothing(self, monkeypatch):
        monkeypatch.setattr("animetext_studio.core.jobs.find_token",
                            lambda *a, **k: (None, "none"))
        pipeline = FakePipeline(token=None)
        run_once(pipeline)
        assert pipeline.seen == [(None, None)]

    def test_a_failing_token_lookup_does_not_stop_the_job(self, monkeypatch):
        def boom(*_a, **_k):
            raise OSError("keyring is on fire")

        monkeypatch.setattr("animetext_studio.core.jobs.find_token", boom)
        pipeline = FakePipeline(token=None)
        assert run_once(pipeline) is JobState.DONE
        assert pipeline.seen == [(None, None)]

    def test_an_offline_job_gets_no_token_and_keeps_its_policy(self, monkeypatch):
        """`paths.offline` means no hub call; exporting a token would lift the policy it asked for."""
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        pipeline = FakePipeline(token="hf_from_panel", offline=True)
        assert run_once(pipeline) is JobState.DONE
        assert pipeline.seen == [(None, None)]
        assert os.environ["HF_HUB_OFFLINE"] == "1"
