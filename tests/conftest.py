"""Shared fixtures: schema loading + a canonical sample result."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from animetext_studio.core.model_store import MODELS_DIR_ENV
from animetext_studio.core.types import (
    BBox, DetectionInfo, ImageInfo, OcrInfo, PipelineResult, TextBlock, TimingMs,
    color_for_index, sha256_bytes, DETECTION_REPO, OCR_REPO, TEXT_LABEL,
)

from animetext_studio.core.config import ResultsConfig as _ResultsConfig

# A test run must not write into the repository, and must not be influenced by a result file
# that a person's own session left next to a sample page. Both are handled here rather than in
# a fixture because a module that builds its `AppConfig` at import time does so before any
# fixture runs:
#
#   autosave=False  no run commits a document on its own;
#   save_dir=<tmp>  and if something writes anyway (an explicit Save all, a config read from
#                   a document with autosave on), it lands in a temp folder instead of beside
#                   `examples/sample_page.png` - where the *next* test would recall it and
#                   inherit the earlier test's output as a phantom bug.
#
# Tests that are about the file (tests/test_p15_results.py) set both keys on their own config,
# which shadows this, and assert against their own temp folders.
import os as _os
import tempfile as _tempfile

_RESULTS_SANDBOX = Path(_tempfile.mkdtemp(prefix="animetext-test-results-"))
_ResultsConfig.autosave = False
_ResultsConfig.save_dir = str(_RESULTS_SANDBOX)
# ...and the environment form, because `save_dir` in a config *document* would otherwise win
# over the patched class default, and a door started as a subprocess (`--headless`, the stdio
# and HTTP servers) never imports this file at all. A window still alive when its own test
# ended can finish a job during some later module - which is exactly how one run wrote a
# result next to `examples/sample_page.png` and handed it to the next test as a bug.
_os.environ["ANIMETEXT_RESULTS_DIR"] = str(_RESULTS_SANDBOX)
# The same for remembered settings: a test that closes a window must not write into whoever's
# home directory, and a leftover file there would silently shape the next run's config.
os.environ["ANIMETEXT_SETTINGS_PATH"] = str(_RESULTS_SANDBOX / "settings.json")


@pytest.fixture(autouse=True)
def _bundle_isolation(tmp_path, request, monkeypatch):
    """Unit tests never see the real on-premises bundle (decision D26).

    Vendoring weights into ``<package>/models`` must not change what an unrelated test
    observes — model listing, the ``source`` label and offline behaviour all read that
    directory. Point the store at an empty temp dir instead, so the suite is green both
    with and without a bundle. Real-model tests (``-m models``) opt back in.
    """
    if request.node.get_closest_marker("models"):
        yield
        return
    monkeypatch.setenv(MODELS_DIR_ENV, str(tmp_path / "empty-bundle"))
    yield

# Single source of truth for shipped schemas: the package itself (decision D6).
from animetext_studio.core.config import load_schema  # noqa: F401,E402  (re-exported)

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "animetext_studio" / "schemas"

@pytest.fixture
def sample_result() -> PipelineResult:
    return PipelineResult(
        image=ImageInfo(
            source="file", file_name="page_01.png", width=1200, height=1700,
            sha256=sha256_bytes(b"fake-image-bytes"),
        ),
        detection=DetectionInfo(
            repo=DETECTION_REPO, model="yolo12m_animetext",
            iou_threshold=0.35, score_threshold=0.05, allow_dynamic=False,
        ),
        ocr=OcrInfo(
            repo=OCR_REPO, device="cpu", max_patches="auto", batch_size=16,
            max_new_tokens=128, crop_padding_px=2, normalize_nfkc=False,
        ),
        timing_ms=TimingMs(detect=412, ocr=1830, total=2260),
        blocks=(
            TextBlock(id=0, bbox=BBox(812, 96, 918, 402), label=TEXT_LABEL,
                      score=0.91, text="……なに!?", reading_order=0,
                      color=color_for_index(0)),
            TextBlock(id=1, bbox=BBox(100, 500, 220, 860), label=TEXT_LABEL,
                      score=0.77, text=None, reading_order=1,
                      color=color_for_index(1),
                      error={"code": "OCR_FAILED", "message": "decoder blew up"}),
        ),
        created_at="2026-11-19T12:00:00+08:00",
    )

# ---------------------------------------------------------------------------
# Part 7 — MCP fixtures (imported lazily: the suite must stay green without the SDK)
# ---------------------------------------------------------------------------

@pytest.fixture
def free_port():
    """A port that was free a moment ago (the usual trick; races are retried by the server)."""
    import socket

    def take() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    return take

@pytest.fixture
def mock_service():
    """A headless `StudioService` on the fake engines — the whole tool surface, no transport."""
    from types import SimpleNamespace

    from animetext_studio.core.config import AppConfig
    from animetext_studio.core.jobs import JobManager
    from animetext_studio.core.pipeline import Pipeline
    from animetext_studio.engines.base import FakeDetectionEngine, FakeOcrEngine
    from animetext_studio.mcp.service import StudioService

    config = AppConfig.default()
    engines = SimpleNamespace(detection=FakeDetectionEngine(), ocr=FakeOcrEngine())
    manager = JobManager(Pipeline(engines.detection, engines.ocr, config))
    return StudioService(manager, config, mock=True)

@pytest.fixture
def mcp_http(mock_service, free_port):
    """A live streamable-http server on a free loopback port: {service, server, info, url}."""
    from animetext_studio.core.config import McpConfig
    from animetext_studio.mcp.server import StudioServer

    mcp_config = McpConfig(enabled=True, transport="streamable-http",
                           host="127.0.0.1", port=free_port())
    server = StudioServer(mock_service, mcp_config)
    info = server.start()
    try:
        yield {"service": mock_service, "server": server, "info": info,
               "url": info["url"]}
    finally:
        server.stop()

@pytest.fixture
def slow_gate(mock_service):
    """Hold the detector of a running job until the test releases it.

    Yields (release, entered): `entered` is set when the job is inside `detect`, so a test
    can be sure it is racing a *running* job and not a job that already finished.
    """
    import threading

    release = threading.Event()
    entered = threading.Event()
    engine = mock_service.manager.pipeline.detection
    original = engine.detect

    def gated(image, model_name, **kwargs):
        entered.set()
        release.wait(20)
        return original(image, model_name, **kwargs)

    engine.detect = gated
    try:
        yield release, entered
    finally:
        release.set()
        engine.detect = original
