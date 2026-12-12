"""GPU placement through the machine's orchestrator: local first, cloud through `place()` once an engine image exists.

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
from collections.abc import Iterator
from typing import Any

import hyperfuel_orchestrator
from hyperfuel_orchestrator import CloudResult, LocalPlacement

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


@contextlib.contextmanager
def gpu_lease(job: str, unit: str) -> Iterator[int]:
    """Place `job` (a key of VRAM_MB) for the unit of work `unit` (a string that identifies it: inputs and output) and hold
    the local lease while the body runs; yields the lease id. Cloud placement is refused loudly (see NO_IMAGE) or, with an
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
        yield placed.lease_id
