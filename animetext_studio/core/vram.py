"""How much room a GPU actually has left, and what to decide about it.

The app used to choose CUDA the moment `torch.cuda.device_count()` said a device existed.
That answers "is there a GPU" and not "is there room on it": another process holding most
of the memory — a trained model left loaded, a game, a second inference server — produces a
device that is visible, present and useless, and the load dies part-way through with a CUDA
out-of-memory error after the weights have been read from disk. That is exactly what the
operator hit on 2026-12-01: `auto` picked `cuda:0`, another process owned the memory, and
there was no failover to CPU and no number in the report to say why.

`mem_get_info` is the number that matters because it reports what the *device* has free
right now, across every process, not what this process has allocated. Everything here is a
measurement plus an arithmetic decision; the reasoning is kept separate from the probe so
both can be tested without a GPU, and the decision is written in the words the operator
needs when the answer is "not this time".

Nothing in this module imports torch: the caller hands in the module it already has, and
`nvidia-smi` is the fallback for a caller that must not import anything heavy (the doctor).
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

__all__ = ["MIB", "GIB", "OVERHEAD", "CUDA_CONTEXT", "DEFAULT_MARGIN_BYTES",
           "UNKNOWN_NEED_BYTES", "VramInfo", "Decision",
           "probe", "probe_torch", "probe_nvidia_smi", "device_index",
           "weights_bytes", "need_for", "plan"]

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

#: A loaded model needs more than its weights: activations, cuDNN workspaces and, for a
#: decoder, the KV cache. Measured loosely on the OCR stack; deliberately a constant rather
#: than a knob, because the number people should tune is the margin they want left over.
OVERHEAD = 1.4

#: What a CUDA device costs before one byte of model: the context, cuDNN handles, the
#: allocator's first segments. It does not scale with the model, which is why it is added
#: rather than folded into `OVERHEAD`.
CUDA_CONTEXT = 512 * MIB

#: What must still be free on the device *after* the model is loaded, for the operator's
#: desktop, for the other engine, and for the allocator's fragmentation. The one number an
#: operator is expected to tune (`ocr.min_free_vram_mb`); 1 GiB is loose enough for a
#: desktop and small enough to still fit a 6 GiB card.
DEFAULT_MARGIN_BYTES = 1 * GIB

#: What to assume a model will need when its weights cannot be inspected (the bundle is
#: absent, or the snapshot resolves to a Hub id). Matches the largest OCR variant.
UNKNOWN_NEED_BYTES = 6 * GIB

#: Element sizes of the dtypes a checkpoint header can name. An unknown name scales by 1.
_ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8, "I32": 4, "I64": 8,
             "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}

#: Bytes of a weight file that land in VRAM per byte on disk, per requested dtype.
#: A 16-bit checkpoint asked to run in fp32 costs twice; a 32-bit one asked to run in
#: fp16 costs half. "auto" keeps whatever the checkpoint stored, so it scales by 1.
_DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2}


def _gib(value: float) -> str:
    return f"{value / GIB:.1f} GiB"


@dataclass(frozen=True)
class VramInfo:
    """Free and total device memory, as reported by one probe at one moment."""

    free_bytes: int
    total_bytes: int
    source: str = "unknown"
    index: int = 0

    @property
    def usable(self) -> bool:
        return self.total_bytes > 0 and self.free_bytes >= 0

    def describe(self) -> str:
        return (f"{_gib(self.free_bytes)} free of {_gib(self.total_bytes)} "
                f"on cuda:{self.index} ({self.source})")


@dataclass(frozen=True)
class Decision:
    """What to do about a device, and the sentence that explains it."""

    use_cuda: bool
    reason: str
    need_bytes: int = 0
    margin_bytes: int = 0
    info: Optional[VramInfo] = None
    #: A decision that only warns: the operator asked for the GPU explicitly, so the app
    #: does not quietly do something else with it.
    warn_only: bool = False

    @property
    def short(self) -> str:
        return "cuda" if self.use_cuda else "cpu"

    @property
    def measured(self) -> bool:
        """False when the decision had no number behind it (nothing to log as a fact)."""
        return self.info is not None


# ---------------------------------------------------------------------------
# The probes
# ---------------------------------------------------------------------------

def probe_torch(torch: Any, index: int = 0) -> Optional[VramInfo]:
    """`torch.cuda.mem_get_info` — free/total across all processes. None on any failure.

    Called with the caller's own torch, because importing it here would put a heavyweight
    import inside a module the doctor and the tests also use.
    """

    try:
        free, total = torch.cuda.mem_get_info(index)
        info = VramInfo(int(free), int(total), "torch.mem_get_info", index)
    except Exception:                                    # noqa: BLE001 - no driver, no GPU
        return None
    return info if info.usable else None


def probe_nvidia_smi(runner: Optional[Callable[..., Any]] = None,
                     index: int = 0) -> Optional[VramInfo]:
    """`nvidia-smi` free/total for one index, for callers that must not import torch.

    `runner` defaults to `subprocess.run` and exists for the tests. Any odd output — MIG
    partitions, a missing driver, a localized build — yields None rather than a guess.
    """

    cmd = ["nvidia-smi", f"--id={index}", "--query-gpu=memory.free,memory.total",
           "--format=csv,noheader,nounits"]
    try:
        run = runner or subprocess.run
        done = run(cmd, capture_output=True, text=True, timeout=10)
        if getattr(done, "returncode", 1) != 0:
            return None
        free_s, _, total_s = (done.stdout or "").strip().partition(",")[::2]
        free, total = int(float(free_s.strip())), int(float(total_s.strip()))
    except Exception:                                    # noqa: BLE001
        return None
    info = VramInfo(free * MIB, total * MIB, "nvidia-smi", index)
    return info if info.usable else None


def probe(index: int = 0, *, torch: Any = None,
          runner: Optional[Callable[..., Any]] = None) -> Optional[VramInfo]:
    """Free/total on one device: the caller's torch, an already-imported torch, nvidia-smi.

    The order is an honesty order, not a speed one: torch measures the device the model
    would actually land on (same driver, same `CUDA_VISIBLE_DEVICES`), and `nvidia-smi`
    reports the physical card, which is a different device set when the environment hides
    some of it. So a live torch wins, an importable torch is next, and the CLI is the
    last witness — better a number than none, and it says which one it was.
    """

    if torch is None:
        torch = sys.modules.get("torch")
    if torch is not None:
        info = probe_torch(torch, index)
        if info is not None:
            return info
    return probe_nvidia_smi(runner, index)


def device_index(requested: str) -> int:
    """Which CUDA index a device string points at (`cuda:1` -> 1, anything else -> 0)."""

    _, _, tail = str(requested or "").partition(":")
    try:
        return max(0, int(tail))
    except ValueError:
        return 0


# ---------------------------------------------------------------------------
# What the model will cost
# ---------------------------------------------------------------------------

def _root(path: Any) -> Optional[Path]:
    """The directory to measure, from a directory, a weight file, a string or nothing.

    A file is answered with its parent because that is where its own weights live: a bundled
    variant is `<models>/<variant>/model.onnx` beside two small JSON files, and the OCR engine
    hands over the snapshot directory itself. Both then mean "the bytes of this model".
    """

    if path is None:
        return None
    try:
        candidate = path if isinstance(path, Path) else Path(str(path))
        if candidate.is_dir():
            return candidate
        return candidate.parent if candidate.is_file() else None
    except Exception:                                    # noqa: BLE001 - odd path, no answer
        return None


def weights_bytes(path: Any) -> int:
    """Total size of the weight files under `path`, or 0 when they are not on disk.

    Only the tensors count: a snapshot directory also holds tokenizer files and configs,
    which are megabytes at most and none of them land in VRAM.
    """

    try:
        root = _root(path)
        if root is None:
            return 0
        total = 0
        for pattern in ("*.safetensors", "*.bin", "*.pt", "*.onnx"):
            for candidate in root.rglob(pattern):
                try:
                    if candidate.is_file() and not candidate.name.startswith("."):
                        total += candidate.stat().st_size
                except OSError:
                    continue
        return total
    except Exception:                                    # noqa: BLE001
        return 0


def _stored_itemsize(path: Path) -> Optional[float]:
    """Average bytes per element in a safetensors header, or None if it cannot be read.

    Reading the header is a few kilobytes at the start of the file — it is the cheap way
    to know whether "0.6 GiB of weights" means fp32 or fp16, which is the difference
    between a correct estimate and one that is out by a factor of two.
    """

    try:
        with open(path, "rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            if length <= 0 or length > 64 * MIB:
                return None
            header = json.loads(handle.read(length))
        elements, items = 0, 0
        for name, entry in header.items():
            if name == "__metadata__" or not isinstance(entry, dict):
                continue
            count = 1
            for dim in entry.get("shape") or ():
                count *= int(dim)
            elements += count
            items += count * _ITEMSIZE.get(str(entry.get("dtype")), 4)
        if elements <= 0:
            return None
        return items / elements
    except Exception:                                    # noqa: BLE001
        return None


def need_for(path: Any = None, dtype: str = "auto") -> int:
    """What a model at `path` is expected to occupy on the device, in bytes.

    Weights x `OVERHEAD` (activations, workspaces, KV cache) + `CUDA_CONTEXT`, which is the
    part that does not scale with the model. `dtype` corrects the on-disk size for the
    precision actually asked for: the OCR snapshot is fp32, so asking for fp16 halves it and
    `auto` leaves it alone. A path with no weights on disk answers `UNKNOWN_NEED_BYTES` —
    the honest answer to "I cannot see the weights" is a conservative number, not a small
    one, because the alternative is promising a device that then refuses the model.
    """

    root = _root(path)
    total = weights_bytes(root) if root is not None else 0
    if not total:
        return UNKNOWN_NEED_BYTES + CUDA_CONTEXT
    scale = 1.0
    wanted = _DTYPE_BYTES.get(str(dtype or "auto").lower())
    if wanted is not None:
        tensors = sorted(root.rglob("*.safetensors"))
        stored = _stored_itemsize(tensors[0]) if tensors else None
        if stored:
            scale = wanted / stored
    return int(total * max(0.25, min(4.0, scale)) * OVERHEAD) + CUDA_CONTEXT


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------

def plan(info: Optional[VramInfo], need_bytes: int, margin_bytes: int, *,
         explicit: bool = False) -> Decision:
    """Decide whether to put a model on the GPU, given one measurement.

    `need_bytes` is the expected footprint (`need_for` already folded in the overhead and
    the CUDA context); `margin_bytes` is what must still be free afterwards, for the
    operator's desktop and for the allocator's fragmentation. `explicit` marks a
    hand-picked `cuda`, which is never switched to CPU behind the request: it warns, and
    lets the load proceed with the numbers in front of everyone.
    """

    need = int(max(0, need_bytes))
    margin = max(0, int(margin_bytes))
    if info is None:
        # No measurement is not a failure: a CPU-only box, a headless driver, a torch
        # built without the call. The choice stays with the caller's intent.
        return Decision(True, "no VRAM measurement available; taking the device as it "
                        "was asked for", need, margin, None, explicit)
    room = info.free_bytes - need
    if room >= margin:
        return Decision(True,
                        f"{info.describe()}: ~{_gib(need)} needed plus {_gib(margin)} of "
                        f"margin, {_gib(room - margin)} still to spare",
                        need, margin, info)
    sentence = (f"{info.describe()}: ~{_gib(need)} needed plus {_gib(margin)} of margin, "
                f"short by {_gib(margin - room)}")
    return Decision(False, sentence, need, margin, info, explicit)


def measure(device: str, weights_path: Any = None, *, margin_bytes: int = DEFAULT_MARGIN_BYTES,
            dtype: str = "auto", visible: int = 0, torch: Any = None,
            runner: Optional[Callable[..., Any]] = None) -> Decision:
    """The whole question, asked once: should this model go on the GPU, right now?

    The engine's job is the device string; this is the arithmetic behind it. `visible` is
    `torch.cuda.device_count()`, which the caller already needed for its own validation, so
    a box with no visible device is answered without spawning `nvidia-smi` — a CPU-only
    machine gets the same short answer it always got, and no subprocess.

    Never raises: a missing driver, a refused probe and an unreadable snapshot all end as a
    `Decision` with a sentence that says which one it was.
    """

    asked = str(device or "auto")
    if asked == "cpu":
        return Decision(False, "cpu was asked for; the device was not measured",
                        0, int(margin_bytes))
    if int(visible) <= 0:
        return Decision(False, "no CUDA device is visible to this process",
                        0, int(margin_bytes))
    need = need_for(weights_path, dtype)
    info = probe(device_index(asked), torch=torch, runner=runner)
    return plan(info, need, int(margin_bytes), explicit=asked.startswith("cuda"))
