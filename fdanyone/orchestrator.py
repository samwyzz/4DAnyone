"""GPU lease from the machine's orchestrator (hyperfueld), through the hyperfuel-orchestrator-py client.

`gpu_lease(job)` takes an ad-hoc lease (owner pid = this process) before a GPU job and releases it afterwards, so the
daemon can free or queue other services and refuse a job that does not fit. If this process dies, the daemon's janitor
ends the lease. There is no fallback that runs the job without a lease: a process the daemon does not know is invisible to
admission. Decision: docs/decisions/0001 (client: docs/decisions/0002). Only what is 4done's own stays here: the VRAM
table and the mapping of the client's errors to ConfigurationError.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator

import hyperfuel_orchestrator

from fdanyone.errors import ConfigurationError

# Worst-case VRAM per job in MB (the card is 24576 MB and the daemon keeps a 1536 MB reserve). Declared estimates, not
# measurements (docs/decisions/0001); override one with FDANYONE_VRAM_MB_<JOB> (upper case) after measuring it.
VRAM_MB: dict[str, int] = {
    "inference": 22000,  # DiT plus VAE on one 24 GB card (the code switches to SDPA and expandable segments there)
    "reconstruct": 12000,  # 4D Gaussian training and rendering
    "render": 6000,
}


def vram_mb(job: str) -> int:
    override = os.environ.get(f"FDANYONE_VRAM_MB_{job.upper()}")
    return int(override) if override else VRAM_MB[job]


@contextlib.contextmanager
def gpu_lease(job: str) -> Iterator[int]:
    """Hold a lease sized for `job` (a key of VRAM_MB) while the body runs; yields the lease id."""

    with contextlib.ExitStack() as stack:
        try:  # only taking the lease maps to ConfigurationError; the body's own errors pass through
            held = stack.enter_context(hyperfuel_orchestrator.lease(vram_mb=vram_mb(job), name=f"4done-{job}"))
        except hyperfuel_orchestrator.DaemonUnavailable as exc:
            raise ConfigurationError(f"{exc} (needs hyperfuel-orchestrator >= 0.3.0)") from None
        except hyperfuel_orchestrator.OrchestratorError as exc:
            raise ConfigurationError(f"The GPU orchestrator refused the request ({exc.status}): {exc}") from None
        yield held.id
