"""P17.2 — the gate reports both weight sets, and downloads only the one you asked for.

A job needs detection weights *and* the OCR snapshot. The gate knew about the first and was
silent about the second, so an offline fresh clone learned about the gap from a failed page
instead of from the launch. These tests hold the four states the OCR check can return and the
one rule that matters: reporting is automatic, fetching is an operator gesture.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from animetext_studio.core import hf_cache, weights_gate
from animetext_studio.core.model_store import OCR_REQUIRED_FILES, OCR_REPO, OCR_REVISION
from animetext_studio.core.weights_gate import (FileVerdict, Report, check_ocr_weights,
                                                gui_action_for, screen_lines)

REPO_DIR = "models--" + OCR_REPO.replace("/", "--")


class Store:
    """The two things `check_ocr_weights` asks a store, and nothing else."""

    def __init__(self, bundle: Path | None = None):
        self.bundle = bundle

    def has_ocr_snapshot(self) -> bool:
        return self.bundle is not None

    def ocr_dir(self) -> Path:
        assert self.bundle is not None
        return self.bundle


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    return root


def put(root: Path, revision: str, name: str) -> Path:
    """A file as a downloader leaves it: under snapshots/<revision>/, real bytes."""
    folder = root / REPO_DIR / "snapshots" / revision
    folder.mkdir(parents=True, exist_ok=True)
    body = b"\x00" * ((1 << 20) + 1) if name.endswith(".safetensors") else b'{"ok": true}'
    path = folder / name
    path.write_bytes(body)
    return path


def all_files(root: Path, revision: str) -> None:
    for name in OCR_REQUIRED_FILES:
        put(root, revision, name)


class TestTheFourStates:
    def test_a_bundled_snapshot_is_ready_without_touching_the_cache(self, cache, tmp_path):
        bundle = tmp_path / "bundle"
        bundle.mkdir()
        for name in OCR_REQUIRED_FILES:
            (bundle / name).write_bytes(b"\x00" * 32)
        verdicts, state, note = check_ocr_weights(Store(bundle))
        assert state == "ready" and "bundle" in note
        assert {v.where for v in verdicts} == {weights_gate.BUNDLE}

    def test_the_cache_counts_only_at_the_pinned_revision(self, cache):
        all_files(cache, OCR_REVISION)
        verdicts, state, note = check_ocr_weights(Store())
        assert state == "ready", note
        assert OCR_REVISION[:12] in note
        assert all(v.state == hf_cache.COMPLETE for v in verdicts)

    def test_another_commit_is_named_as_another_commit(self, cache):
        all_files(cache, "d" * 40)                     # a real snapshot, the wrong model
        _verdicts, state, note = check_ocr_weights(Store())
        assert state == "wrong-revision"
        assert "different commit" in note and "--install-weights --ocr" in note

    def test_missing_offline_is_a_dead_end_that_names_the_flag(self, cache):
        _verdicts, state, note = check_ocr_weights(Store(), offline=True)
        assert state == "missing" and "network is off" in note
        assert "--install-weights --ocr" in note

    def test_missing_online_says_the_first_page_fetches_it(self, cache):
        _verdicts, state, note = check_ocr_weights(Store())
        assert state == "missing" and "public repo" in note


class TestFetchingIsAGesture:
    def test_looking_never_calls_the_network(self, cache, monkeypatch):
        def boom(*_a, **_k):
            raise AssertionError("the check went to the network without being asked")

        monkeypatch.setattr(weights_gate, "_download", boom)
        _verdicts, state, _note = check_ocr_weights(Store())
        assert state == "missing"

    def test_fetching_downloads_the_pinned_revision_and_then_reads_the_disk(
            self, cache, monkeypatch):
        calls: list[dict] = []

        def fake(repo_id, filename, token, cache_dir, progress=None, local_dir=None,
                 revision=None):
            calls.append({"repo": repo_id, "file": filename, "revision": revision})
            return put(cache, revision or OCR_REVISION, filename)

        monkeypatch.setattr(weights_gate, "_download", fake)
        _verdicts, state, note = check_ocr_weights(Store(), fetch=True)
        assert state == "ready", note
        assert {c["revision"] for c in calls} == {OCR_REVISION}
        assert {c["repo"] for c in calls} == {OCR_REPO}

    def test_offline_fetch_is_ignored_rather_than_attempted(self, cache, monkeypatch):
        monkeypatch.setattr(weights_gate, "_download",
                            lambda *_a, **_k: pytest.fail("offline fetch was attempted"))
        _verdicts, state, _note = check_ocr_weights(Store(), offline=True, fetch=True)
        assert state == "missing"


class TestTheReport:
    def _report(self, **kwargs) -> Report:
        report = Report(variants=("yolo12m_animetext",), with_ocr=True)
        report.states["yolo12m_animetext"] = weights_gate.READY
        report.files.append(FileVerdict("yolo12m_animetext", "model.onnx", hf_cache.COMPLETE))
        report.files.append(FileVerdict("ocr", "model.safetensors", hf_cache.ABSENT))
        for key, value in kwargs.items():
            setattr(report, key, value)
        return report

    def test_the_launch_line_names_both_sets(self):
        lines = screen_lines(self._report(ocr_state="missing", ocr_note="not on this machine"))
        assert lines[0] == "1 of 1 variants ready"
        assert any(line.startswith("ocr: missing") for line in lines)

    def test_ocr_missing_online_is_still_a_runnable_job(self):
        assert self._report(ocr_state="missing", ocr_fixable=True).job_ready is True

    def test_ocr_missing_offline_is_not(self):
        report = self._report(ocr_state="missing", ocr_fixable=False, offline=True)
        assert report.job_ready is False

    def test_the_panel_offers_to_fetch_it(self):
        report = self._report(ocr_state="missing", ocr_fixable=True)
        assert gui_action_for(report) == ("fetch the OCR weights", "ocr-fetch")

    def test_nothing_is_offered_when_it_is_already_there(self):
        report = self._report(ocr_state="ready")
        assert gui_action_for(report) is None
