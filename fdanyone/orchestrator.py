"""GPU placement through the machine's orchestrator: local first, cloud through `place()` once an engine image exists.

The lease names the card (decision 0008): unless the caller named devices, this process and its workers see only that one,
so `cuda:0` is the leased GPU and no code here picks a device. A daemon that does not name the card (older than
hyperfuel-orchestrator 0.7.0) is refused: the run never guesses.

`gpu_lease(job, unit)` asks `hyperfuel_orchestrator.place()` (Hyperfuel decision 0013) where a GPU job runs. A local placement
is an ad-hoc lease (owner pid = this process) that is held while the body runs and released afterwards, also on failure; if
this process dies the daemon's janitor ends it. There is no way to run the job without a placement: a process the daemon does
not know is invisible to admission. Decisions: docs/decisions/0001 (lease), 0002 (client), 0003 (place). Only what is 4done's
own stays here: the VRAM table, the job spec (privacy, cap, wait, engine image from configuration) and the mapping of the
client's refusals to ConfigurationError.

Configuration (environment, all optional):
  FDANYONE_VRAM_MB_<JOB>    override the VRAM figure of a job after measuring it
  FDANYONE_MAX_WAIT_S       how long to wait for a busy GPU before spilling to the cloud (default 300)
  FDANYONE_CLOUD_IMAGE      the published engine image; unset: no engine block, and a cloud placement is refused loudly (NO_IMAGE)
  FDANYONE_CLOUD_CMD        the command the image runs (default: the job's own CLI)
  FDANYONE_CLOUD_CAP_NUSD   spend cap per job in nano-USD (default 5 USD); only used when an image is configured
  FDANYONE_CLOUD_MAX_MINUTES  run deadline in the cloud (default 60)
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
from collections.abc import Iterator, MutableMapping, Sequence
from typing import Any

import hyperfuel_orchestrator
from hyperfuel_orchestrator import CloudResult, GpuInfo, GpuUnknown, LocalPlacement, require_gpu

from fdanyone.errors import ConfigurationError

# VRAM per job in MB (the card is 24576 MB and the daemon keeps a 1536 MB reserve). "inference" is a declared worst case
# for one 24 GB card (see docs/decisions/0003 for what was measured); override one with FDANYONE_VRAM_MB_<JOB> (upper case).
VRAM_MB: dict[str, int] = {
    "inference": 23000,  # DiT plus VAE; upstream measured peak 21.55 allocated on an RTX 3090 (docs/inference_performance.md); 23040 is the most the daemon grants a 24 GB card
    "reconstruct": 12000,  # 4D Gaussian training and rendering
    "render": 6000,
}

# What the cloud engine runs when FDANYONE_CLOUD_CMD is not set, and how long the job is expected to take (seconds).
CLOUD_CMD: dict[str, str] = {"inference": "python inference.py", "reconstruct": "python reconstruct.py", "render": "python reconstruct.py render"}
EXPECTED_S: dict[str, int] = {"inference": 600, "reconstruct": 1800, "render": 120}

CUDA_ALLOCATOR_CONF = "PYTORCH_CUDA_ALLOC_CONF"
CUDA_MAX_SPLIT_SIZE_MB = 4096
LOW_MEMORY_GPU_MAX_MB = 24 * 1024
CUDA_HEADROOM_BYTES = 512 * 1024**2  # for what CUDA itself and the desktop take while a run goes on

DEFAULT_MAX_WAIT_S = 300
DEFAULT_CAP_NUSD = 5_000_000_000  # 5 USD
DEFAULT_MAX_MINUTES = 60

NO_IMAGE = (
    "cloud placement needs a published engine image: owner approval for a registry pending, Hyperfuel decision 0013 "
    "(set FDANYONE_CLOUD_IMAGE once one exists)"
)


def vram_mb(job: str) -> int:
    override = os.environ.get(f"FDANYONE_VRAM_MB_{job.upper()}")
    return int(override) if override else VRAM_MB[job]


def idempotency_key(job: str, unit: str) -> str:
    """Stable per unit of work (the same job on the same inputs and output retries the same cloud run, never a second one)."""
    return f"4done-{job}-{hashlib.sha256(unit.encode('utf-8')).hexdigest()[:20]}"


def job_spec(job: str, unit: str) -> dict[str, Any]:
    """The placement job for `job` (a key of VRAM_MB): always `private_vetted` and capped, with an `engine` block only when an
    image is configured. Without one place() still places locally and refuses `no_image` (NoImage) before any hold only when
    it would have to choose the cloud (hyperfuel-orchestrator-py >= 0.4.1; the owner pid goes with the call, >= 0.4.2)."""
    spec: dict[str, Any] = {
        "idempotency_key": idempotency_key(job, unit),
        "class": "batch",
        "vram_mb": vram_mb(job),
        "privacy": "private_vetted",  # owner media: only vetted (datacenter) hosts, never public
        "cap_nusd": int(os.environ.get("FDANYONE_CLOUD_CAP_NUSD") or DEFAULT_CAP_NUSD),
        "max_wait_s": int(os.environ.get("FDANYONE_MAX_WAIT_S") or DEFAULT_MAX_WAIT_S),
    }
    image = (os.environ.get("FDANYONE_CLOUD_IMAGE") or "").strip()
    if image:
        spec["engine"] = {
            "image": image,
            "cmd": os.environ.get("FDANYONE_CLOUD_CMD") or CLOUD_CMD[job],
            "max_minutes": int(os.environ.get("FDANYONE_CLOUD_MAX_MINUTES") or DEFAULT_MAX_MINUTES),
            "expected_s": EXPECTED_S[job],
        }
    return spec


def _refusal(exc: hyperfuel_orchestrator.PlacementRefused) -> ConfigurationError:
    result = exc.result or {}
    if isinstance(exc, hyperfuel_orchestrator.OverCap):
        return ConfigurationError(f"The placement cap does not cover this job ({exc.reason}); raise FDANYONE_CLOUD_CAP_NUSD or free the local GPU")
    if isinstance(exc, hyperfuel_orchestrator.NoImage):  # the layer refuses before any hold, only when the cloud was chosen
        if result.get("daemon_unreachable"):
            return ConfigurationError(f"{exc.reason} (start hyperfueld; and {NO_IMAGE})")
        return ConfigurationError(f"The job does not run locally ({exc.reason}) and {NO_IMAGE}")
    return ConfigurationError(f"The GPU orchestrator refused the job ({exc.code}): {exc.reason}")


def is_low_memory(gpu: GpuInfo) -> bool:
    """Whether the leased card has at most 24 GiB of device memory."""
    return gpu.total_mb <= LOW_MEMORY_GPU_MAX_MB


def configure_inference_cuda_allocator(
    environment: MutableMapping[str, str] | None = None,
    *,
    use_expandable_segments: bool = False,
) -> None:
    """Configure the long-lived DiT allocator before the first PyTorch import."""

    environment = os.environ if environment is None else environment
    current = environment.get(CUDA_ALLOCATOR_CONF, "").strip()
    options = tuple(option.strip() for option in current.split(",") if option.strip())
    keys = {option.partition(":")[0] for option in options}
    backend = next((option.partition(":")[2] for option in options if option.partition(":")[0] == "backend"), None)
    if backend not in {None, "native"}:
        return
    additions: list[str] = []
    if use_expandable_segments and "expandable_segments" not in keys:
        additions.append("expandable_segments:True")
    if "max_split_size_mb" not in keys:
        additions.append(f"max_split_size_mb:{CUDA_MAX_SPLIT_SIZE_MB}")
    if additions:
        environment[CUDA_ALLOCATOR_CONF] = ",".join((*options, *additions))


def limit_cuda_memory(cuda=None, *, platform: str = sys.platform) -> None:
    """On Windows, keep PyTorch's reserved memory inside what each visible card has free. Call it after the allocator is
    configured and before a model is loaded.

    Expandable segments do not exist there, so the 5 to 6 GiB FFN buffer fragments the cache, and Windows does not refuse
    the excess: it swaps card memory to system memory. Measured on an RTX 3090 (2026-12-26): 30.6 GiB reserved for 19.5
    GiB in use and 328 s a denoising step; with this limit 21.7 GiB and 87 s. At the limit PyTorch reuses its cache.
    """
    if platform != "win32":
        return
    if cuda is None:
        from torch import cuda
    if not cuda.is_available():
        return
    for device in range(cuda.device_count()):
        free, total = cuda.mem_get_info(device)
        cuda.set_per_process_memory_fraction(max(0, free - CUDA_HEADROOM_BYTES) / total, device)


def validate_gpu_ids(gpu_ids: Sequence[int] | None, available: int) -> tuple[int, ...]:
    """Validate the CUDA-visible indices a user named, without initializing CUDA."""
    if available <= 0:
        raise ConfigurationError("4DAnyone requires at least one available CUDA device.")
    if gpu_ids is None:
        selected = tuple(range(available))
    else:
        if isinstance(gpu_ids, (str, bytes)) or not isinstance(gpu_ids, Sequence) or not gpu_ids:
            raise ConfigurationError("gpu_ids must be a non-empty list of CUDA-visible device IDs.")
        selected = tuple(gpu_ids)
        invalid = [gpu_id for gpu_id in selected if isinstance(gpu_id, bool) or not isinstance(gpu_id, int)]
        if invalid:
            raise ConfigurationError(f"gpu_ids must contain only integers, got {invalid!r}.")
        if len(set(selected)) != len(selected):
            raise ConfigurationError(f"gpu_ids must not contain duplicates, got {list(selected)!r}.")

    unavailable = [gpu_id for gpu_id in selected if gpu_id < 0 or gpu_id >= available]
    if unavailable:
        raise ConfigurationError(
            f"gpu_ids contains unavailable CUDA-visible device IDs {unavailable}; visible device count is {available}."
        )
    return selected


def select_cuda_device(device: str) -> tuple[str, int]:
    """Validate, select, and normalize one CUDA device (among the visible ones)."""
    import torch

    try:
        requested = torch.device(device)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ConfigurationError(f"Invalid CUDA device {device!r}.") from exc
    if requested.type != "cuda" or not torch.cuda.is_available():
        raise ConfigurationError(f"4DAnyone requires an available CUDA device, got {device!r}.")
    index = torch.cuda.current_device() if requested.index is None else requested.index
    if index < 0 or index >= torch.cuda.device_count():
        raise ConfigurationError(
            f"CUDA device index {index} is unavailable; visible device count is {torch.cuda.device_count()}."
        )
    torch.cuda.set_device(index)
    return f"cuda:{index}", index


def run_devices(gpu_ids: Sequence[int] | None = None) -> tuple[str, ...]:
    """The CUDA devices of this run: all this process sees (the leased card), or the ones the user named."""
    import torch

    selected = validate_gpu_ids(gpu_ids, torch.cuda.device_count() if torch.cuda.is_available() else 0)
    torch.cuda.set_device(selected[0])
    return tuple(f"cuda:{gpu_id}" for gpu_id in selected)


def _show_only(gpu: GpuInfo) -> None:
    """Restrict this process, and the workers it starts, to the leased card. By UUID: the daemon's index is in PCI bus
    order, CUDA's need not be."""
    uuid = str(gpu.uuid)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        names = [name.strip().lower() for name in visible.split(",") if name.strip()]
        # an entry is a UUID (possibly shortened) or an index
        if not any(uuid.lower().startswith(name) if name.startswith("gpu-") else name == str(gpu.index) for name in names):
            raise ConfigurationError(
                f"The GPU lease is on GPU {gpu.index} ({uuid}), which CUDA_VISIBLE_DEVICES={visible!r} hides; "
                "unset it, or include that GPU."
            )
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized() and torch.cuda.device_count() > 1:
        raise ConfigurationError("CUDA was initialised before the GPU lease; run the job in a fresh process.")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid


@contextlib.contextmanager
def gpu_lease(job: str, unit: str, *, devices_named: bool = False) -> Iterator[GpuInfo]:
    """Place `job` (a key of VRAM_MB) for the unit of work `unit` (a string that identifies it: inputs and output) and hold
    the local lease while the body runs; yields the leased GPU. Unless `devices_named` (the user chose devices among the
    visible ones), the process is restricted to that GPU. Cloud placement is refused loudly (see NO_IMAGE) or, with an
    image configured, runs remotely and is reported as an error since its outputs cannot be collected yet (decision 0003)."""
    spec = job_spec(job, unit)
    has_image = "engine" in spec
    try:  # only placing maps to ConfigurationError; the body's own errors pass through
        # The lease belongs to this process (it holds it while the body runs; if it dies the daemon's janitor ends it). Since
        # hyperfuel-orchestrator-py 0.4.2 a place job states its owner; 4done says it instead of relying on the default.
        placed = hyperfuel_orchestrator.place(spec, keys_profile="cloud" if has_image else None, owner_pid=os.getpid())
    except hyperfuel_orchestrator.PlacementRefused as exc:
        raise _refusal(exc) from None
    except hyperfuel_orchestrator.CliNotFound as exc:
        raise ConfigurationError(f"{exc}") from None
    except hyperfuel_orchestrator.PlacementError as exc:  # includes PlacementTimeout: retry with the same key (it is stable)
        raise ConfigurationError(f"GPU placement failed: {exc}") from None
    if isinstance(placed, CloudResult):
        placed.check()
        raise ConfigurationError(
            f"The job ran in the cloud (run {placed.run_id}, billed {placed.billed_nusd} nUSD) but its outputs cannot be "
            "collected into this checkout yet: an object store for inputs and outputs is pending the owner (Hyperfuel decision 0013)"
        )
    assert isinstance(placed, LocalPlacement)
    with placed:
        try:
            gpu = require_gpu(placed.gpu)
        except GpuUnknown as exc:
            raise ConfigurationError(f"{exc}") from None
        if not devices_named:
            _show_only(gpu)
        yield gpu
