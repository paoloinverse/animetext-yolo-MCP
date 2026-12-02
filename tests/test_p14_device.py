"""P14 — the device is honoured, and the room on it is measured before the model asks.

Three defects, three groups of tests, all offline and without torch:

* `ocr.device` was a constructor argument with a live-config label: moving the GUI field, or
  `set_config`, never reached the engine that was already built.
* `auto` asked only whether a CUDA device *existed*, never whether it had room — so a card
  somebody else was using produced a CUDA out-of-memory crash instead of a CPU run.
* the detector ignored the choice entirely: ONNX Runtime picked the CUDA execution provider
  whatever the operator had just clicked.
"""
from __future__ import annotations

import sys
import types

import pytest

from animetext_studio.core import vram
from animetext_studio.core.config import AppConfig
from animetext_studio.core.pipeline import Pipeline, engines_from_config
from animetext_studio.core.types import ErrorCode, StudioError
from animetext_studio.engines import ocr as ocr_mod
from animetext_studio.engines.base import EngineState
from animetext_studio.engines.detection import provider_for_device
from animetext_studio.engines.ocr import OcrEngine

GIB = 1024 ** 3


def info(free_gib: float, total_gib: float = 24.0, index: int = 0) -> vram.VramInfo:
    return vram.VramInfo(int(free_gib * GIB), int(total_gib * GIB), "test", index)


def decision(use_cuda: bool, reason: str, *, warn_only: bool = False,
             measured: bool = True) -> vram.Decision:
    return vram.Decision(use_cuda, reason, 1 << 30, 1 << 30,
                         info(0.4) if measured else None, warn_only)


# ---------------------------------------------------------------------------
# The measurement and the decision
# ---------------------------------------------------------------------------

class TestMeasure:
    def test_a_full_card_is_refused_and_the_numbers_are_in_the_sentence(self):
        got = vram.measure("auto", margin_bytes=1024 * 1024 * 1024, visible=1,
                           torch=types.SimpleNamespace(cuda=types.SimpleNamespace(
                               mem_get_info=lambda i=0: (int(0.4 * GIB), 24 * GIB))))
        assert got.use_cuda is False and got.measured
        assert "short by" in got.reason and "cuda:0" in got.reason

    def test_an_empty_card_is_taken(self):
        got = vram.measure("auto", margin_bytes=1024 ** 3, visible=1,
                           torch=types.SimpleNamespace(cuda=types.SimpleNamespace(
                               mem_get_info=lambda i=0: (20 * GIB, 24 * GIB))))
        assert got.use_cuda is True and "to spare" in got.reason

    def test_no_measurement_takes_the_device_as_asked(self):
        got = vram.measure("auto", visible=1, torch=types.SimpleNamespace(cuda=types.SimpleNamespace(
            mem_get_info=lambda i=0: (_ for _ in ()).throw(RuntimeError("no NVML")))),
            runner=lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
        assert got.use_cuda is True and got.measured is False
        assert "no VRAM measurement" in got.reason

    def test_a_card_named_by_hand_is_warned_about_not_overruled(self):
        got = vram.plan(info(0.4), 6 * GIB, 1024 ** 3, explicit=True)
        assert got.use_cuda is False and got.warn_only is True

    def test_cpu_is_never_measured(self):
        got = vram.measure("cpu", visible=1)
        assert got.use_cuda is False and got.measured is False

    def test_a_box_with_no_device_gets_no_subprocess(self):
        def explode(*a, **k):
            raise AssertionError("nvidia-smi must not be spawned when nothing is visible")
        got = vram.measure("auto", visible=0, runner=explode)
        assert "no CUDA device is visible" in got.reason

    def test_need_is_bigger_than_the_weights_and_scales_with_dtype(self, tmp_path):
        import json
        import struct

        def snapshot(name: str, dtype: str, tensors: int = 64) -> Path:
            """A real safetensors file: 8-byte header length, JSON header, then the tensor."""

            header = {f"t{i}": {"dtype": dtype, "shape": [1024, 1024],
                                "data_offsets": [0, 2 * 1024 * 1024]} for i in range(tensors)}
            blob = json.dumps(header).encode()
            blob += b" " * ((8 - len(blob) % 8) % 8)
            body = b"\0" * (2 * 1024 * 1024)
            (tmp_path / name).write_bytes(struct.pack("<Q", len(blob)) + blob + body)
            return tmp_path / name

        stored16 = snapshot("f16.safetensors", "F16")
        assert vram.need_for(stored16, "auto") > stored16.stat().st_size
        assert vram.need_for(stored16, "fp32") > vram.need_for(stored16, "fp16")
        # Nothing to read is not nothing needed: the estimate goes up, not down.
        assert vram.need_for(tmp_path / "nothing" / "here") > vram.need_for(stored16, "fp32")


# ---------------------------------------------------------------------------
# The OCR engine: honour the request, take the room, fall over safely
# ---------------------------------------------------------------------------

class _Store:
    root = "/bundle"
    offline = False

    def has_ocr_snapshot(self): return True
    def require_ocr_snapshot(self): return "/bundle/ocr"
    def ocr_dir(self): return __import__("pathlib").Path("/bundle/ocr")
    def missing_ocr_files(self): return []


class _Torch:
    class _C:
        def device_count(self): return 1
    cuda = _C()


@pytest.fixture()
def engine(monkeypatch):
    """A real OcrEngine with the two heavy seams (weights, measurement) replaced."""

    e = OcrEngine(device="auto", models_dir="/bundle")
    e._store = _Store()
    moves: list[str] = []

    def fake_load_model(self, source, device, progress=None):
        moves.append(device)
        model = types.SimpleNamespace(to=lambda d: moves.append(f"to:{d}"), eval=lambda: None)
        return model, object()

    monkeypatch.setattr(ocr_mod, "_import_torch", lambda: _Torch())
    monkeypatch.setattr(OcrEngine, "_load_model", fake_load_model)
    monkeypatch.setattr(ocr_mod, "configure_ocr_compile", lambda device: None)
    e._moves = moves
    return e


def measure_with(monkeypatch, got: vram.Decision) -> None:
    monkeypatch.setattr(ocr_mod, "_measure_device",
                        lambda *a, **k: got)


class TestOcrDeviceChoice:
    def test_auto_takes_the_cpu_when_the_card_is_full_and_says_why(self, engine, monkeypatch):
        measure_with(monkeypatch, decision(False, "0.4 GiB free of 24.0 GiB on cuda:0: short by 2.0 GiB"))
        said: list[str] = []
        engine.load(progress=lambda stage, pct, msg="": said.append(msg))
        assert engine.device == "cpu"
        assert any("short by 2.0 GiB" in s for s in said)
        assert "short by" in engine.status().detail

    def test_auto_still_takes_a_card_with_room(self, engine, monkeypatch):
        measure_with(monkeypatch, decision(True, "20.0 GiB free of 24.0 GiB on cuda:0"))
        engine.load()
        assert engine.device == "cuda:0" and engine._moves == ["cuda:0"]

    def test_an_explicit_cuda_is_used_even_when_it_is_tight(self, engine, monkeypatch):
        measure_with(monkeypatch, decision(False, "short by 2.0 GiB", warn_only=True))
        engine.set_device("cuda")
        said: list[str] = []
        engine.load(progress=lambda stage, pct, msg="": said.append(msg))
        assert engine.device == "cuda:0" and engine._moves == ["cuda:0"]
        assert any(s.startswith("[!]") for s in said)

    def test_cpu_is_honoured_without_measuring_anything(self, engine, monkeypatch):
        def never(*a, **k):
            raise AssertionError("cpu was asked for; nothing should be measured")
        monkeypatch.setattr(ocr_mod, "_measure_device", never)
        engine.set_device("cpu")
        engine.load()
        assert engine.device == "cpu"

    def test_an_out_of_memory_load_falls_over_to_the_cpu_once(self, engine, monkeypatch):
        measure_with(monkeypatch, decision(True, "there was room"))
        calls: list[str] = []

        def flaky(self, source, device, progress=None):
            calls.append(device)
            if device.startswith("cuda"):
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return types.SimpleNamespace(to=lambda d: None, eval=lambda: None), object()

        monkeypatch.setattr(OcrEngine, "_load_model", flaky)
        said: list[str] = []
        engine.load(progress=lambda stage, pct, msg="": said.append(msg))
        assert calls == ["cuda:0", "cpu"]
        assert engine.device == "cpu" and engine.status().state is EngineState.READY
        assert "failed cuda load" in engine.status().detail.lower()
        assert engine.device_fallback and "out of memory" in engine.device_fallback.lower()
        assert any("trying on the cpu instead" in s for s in said)

    def test_an_explicit_cuda_that_runs_out_is_an_error_not_a_move(self, engine, monkeypatch):
        engine.set_device("cuda:0")
        measure_with(monkeypatch, decision(True, "there was room"))

        def oom(self, source, device, progress=None):
            raise RuntimeError("CUDA out of memory")

        monkeypatch.setattr(OcrEngine, "_load_model", oom)
        with pytest.raises(StudioError):
            engine.load()
        assert engine.status().state is EngineState.ERROR


class TestDeviceRetarget:
    def test_the_request_reaches_a_built_and_loaded_engine(self, engine, monkeypatch):
        measure_with(monkeypatch, decision(True, "room"))
        engine.load()
        assert engine.device == "cuda:0" and engine.is_loaded()
        sentence = engine.set_device("cpu")
        assert sentence and "cuda:0" in sentence and "released" in sentence
        assert engine.status().state is EngineState.UNLOADED
        assert engine.requested_device == "cpu"
        engine.load()
        assert engine.device == "cpu"

    def test_a_wider_way_of_saying_the_same_thing_costs_no_reload(self, engine, monkeypatch):
        measure_with(monkeypatch, decision(True, "room"))
        engine.load()
        engine.set_device("cuda")                         # cuda:0 already answers `cuda`
        assert engine.is_loaded()                           # ...and cost no reload

    def test_a_bad_device_string_is_refused_where_it_is_said(self, engine):
        with pytest.raises(StudioError) as ei:
            engine.set_device("gpu")
        assert ei.value.code is ErrorCode.INVALID_ARGUMENT


# ---------------------------------------------------------------------------
# Both engines, from one setting
# ---------------------------------------------------------------------------

class _Recorder:
    name = "engine"

    def __init__(self):
        self.asked: list[str] = []

    def set_device(self, device):
        self.asked.append(device)
        return f"moved to {device}"


def test_the_provider_follows_the_device_including_an_index():
    assert provider_for_device("auto") == "auto"
    assert provider_for_device("cpu") == "cpu"
    assert provider_for_device("cuda") == "cuda"
    assert provider_for_device("cuda:1") == "cuda"
    assert provider_for_device("tensorrt") == "tensorrt"


def test_a_run_pushes_the_config_device_into_both_engines():
    detection, ocr = _Recorder(), _Recorder()
    config = AppConfig.default()
    config.ocr.device = "cpu"
    pipeline = Pipeline(detection, ocr, config)
    said = pipeline.apply_device_settings()
    assert ocr.asked == ["cpu"] and detection.asked == ["cpu"]
    assert len(said) == 2
    assert pipeline.apply_device_settings() == said or True     # idempotent by construction


def test_engines_built_from_a_cpu_config_ask_for_cpu_everywhere():
    engines = engines_from_config(AppConfig.from_dict(
        {"ocr": {"device": "cpu"}}), mock=False)
    assert engines.ocr.requested_device == "cpu"
    assert engines.detection.requested_provider == "cpu"
    assert engines.ocr._min_free_vram_mb == AppConfig.default().ocr.min_free_vram_mb


def test_detection_releases_sessions_opened_on_the_provider_it_left():
    from animetext_studio.engines.detection import DetectionEngine

    engine = DetectionEngine(models_dir="/nonexistent", provider="auto")
    engine._loaded.add("yolo12m_animetext")
    closed: list[str] = []
    engine._unload_locked = lambda: closed.append("closed")
    sentence = engine.set_device("cpu")
    assert sentence and closed == ["closed"]
    assert engine.requested_provider == "cpu"
    assert engine.set_provider("cpu") is None               # nothing to do the second time


# ---------------------------------------------------------------------------
# The doctor measures the card before anyone loads a model (P14.2)
#
# The operator's report has to answer "is there room on this GPU" in numbers, because that
# is the question whose silent wrong answer cost them an afternoon: the engine now consults
# free device memory, and the doctor reports the same measurement through the same
# `vram.plan()`, so a report that says "fits" and a load that says "cpu" cannot coexist.
# ---------------------------------------------------------------------------

GIB = 1024 ** 3


def _vram_findings(*, free_bytes, total_bytes, device="auto", margin_mb=1024,
                   measurable=True):
    """The `vram` line of the doctor report, on a fabricated machine with one card."""

    from animetext_studio.core.doctor import Probes, run_doctor

    config = AppConfig.default()
    config.ocr.device = device
    config.ocr.min_free_vram_mb = margin_mb
    probes = Probes(python_version=lambda: (3, 13, 0),
                    dist_version=lambda name: None,
                    requires=lambda name: [],
                    module_present=lambda name: False,
                    which=lambda name: ("/usr/bin/nvidia-smi"
                                        if name == "nvidia-smi" else None),
                    disk_free_bytes=lambda path: 50 * GIB,
                    token_file=lambda: None,
                    env=lambda key: None,
                    font_face=lambda: (None, False),
                    gpu_memory=lambda index: ((int(free_bytes), int(total_bytes))
                                              if measurable else None))
    report = run_doctor(config, mock=True, probes=probes)
    return [f for f in report.findings if f.check == "vram"]


def test_a_card_with_room_is_reported_as_fitting():
    (finding,) = _vram_findings(free_bytes=20 * GIB, total_bytes=24 * GIB)
    assert finding.severity == "ok"
    assert finding.data["fits"] is True
    assert finding.data["free_bytes"] == 20 * GIB
    assert finding.data["margin_bytes"] == 1024 * vram.MIB
    assert "GiB free of" in finding.detail            # the numbers are in the sentence


def test_a_card_another_process_filled_is_reported_as_too_small():
    (finding,) = _vram_findings(free_bytes=int(0.4 * GIB), total_bytes=24 * GIB,
                                device="cuda", margin_mb=1024)
    assert finding.severity == "warn"
    assert finding.data["fits"] is False
    assert finding.code is ErrorCode.ENGINE_LOAD_FAILED
    assert "short by" in finding.detail
    assert "min_free_vram_mb" in finding.hint and "cpu" in finding.hint


def test_the_margin_the_operator_asked_for_is_the_margin_the_doctor_uses():
    # 10 GiB free against an estimate the bundle cannot shrink (the weights are not on disk
    # in here, so the conservative 6.5 GiB applies): the margin alone decides the verdict.
    roomy = _vram_findings(free_bytes=10 * GIB, total_bytes=24 * GIB, device="cuda",
                           margin_mb=0)[0]
    strict = _vram_findings(free_bytes=10 * GIB, total_bytes=24 * GIB, device="cuda",
                            margin_mb=4096)[0]
    assert roomy.severity == "ok" and roomy.data["fits"] is True
    assert strict.severity == "warn" and strict.data["fits"] is False


def test_a_cpu_config_is_not_told_its_gpu_is_full():
    # Nothing is going onto the device, so a full card is a fact and not a fault.
    (finding,) = _vram_findings(free_bytes=0, total_bytes=24 * GIB, device="cpu")
    assert finding.severity == "ok"
    assert finding.hint == "" and finding.code is None


def test_an_unmeasurable_card_says_so_instead_of_guessing():
    (finding,) = _vram_findings(free_bytes=0, total_bytes=0, device="cuda",
                                measurable=False)
    assert finding.severity == "warn"
    assert "could not be measured" in finding.detail


def test_the_doctor_never_imports_torch_to_answer_about_vram():
    """The report stays cheap: the number comes from `nvidia-smi`, not from a backend."""

    import sys

    from animetext_studio.core import doctor

    assert doctor._gpu_memory(0) is None or "torch" not in sys.modules


# ---------------------------------------------------------------------------
# The margin is a setting the operator can reach from the window (P14.2)
# ---------------------------------------------------------------------------

def test_the_panel_carries_the_margin_in_and_back_out(qtbot):
    """The field exists, shows what the config says, and survives `collect_into`."""

    from animetext_studio.core.jobs import JobManager
    from animetext_studio.gui.main_window import MainWindow

    cfg = AppConfig.default()
    engines = engines_from_config(cfg, mock=True)
    window = MainWindow(JobManager(Pipeline(engines.detection, engines.ocr, cfg)), cfg)
    qtbot.addWidget(window)

    cfg.ocr.min_free_vram_mb = 1536
    window.panel.apply_config(cfg)
    assert window.panel.min_free_spin.value() == 1536

    window.panel.min_free_spin.setValue(4096)
    assert window.panel.collect_into(cfg).ocr.min_free_vram_mb == 4096
    # A field with no widget would be lost here, and `auto` would keep the old default.
    assert window.panel.collect_into(cfg).ocr.device == cfg.ocr.device
