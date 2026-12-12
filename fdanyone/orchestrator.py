"""GPU lease from the machine's orchestrator (hyperfueld, layer hyperfuel-orchestrator), standard library only.

`gpu_lease(name, vram_mb)` takes an ad-hoc lease (`POST /v1/acquire/adhoc`, owner pid = this process) before a GPU
job and releases it afterwards, so the daemon can free or queue other services and refuse a job that does not fit.
If this process dies, the daemon's janitor ends the lease. There is no fallback that runs the job without a lease: a
process the daemon does not know is invisible to admission. Decision: docs/decisions/0001.

The daemon is found at `HYPERFUEL_ORCH_URL` (default `http://127.0.0.1:18900`, the daemon's default port).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Iterator

from fdanyone.errors import ConfigurationError

DEFAULT_URL = "http://127.0.0.1:18900"
LOGGER = logging.getLogger("fdanyone.orchestrator")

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


def _post(path: str, body: dict, timeout: float = 120.0) -> dict:
    base = os.environ.get("HYPERFUEL_ORCH_URL", DEFAULT_URL).rstrip("/")
    request = urllib.request.Request(
        base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            message = json.loads(exc.read()).get("message", "")
        except (ValueError, AttributeError):
            message = ""
        raise ConfigurationError(f"The GPU orchestrator refused the request ({exc.code}): {message or exc.reason}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ConfigurationError(
            f"The GPU orchestrator is not reachable at {base} ({exc}); start hyperfueld (hyperfuel-orchestrator >= 0.3.0) first."
        ) from None


@contextlib.contextmanager
def gpu_lease(job: str) -> Iterator[int]:
    """Hold a lease sized for `job` (a key of VRAM_MB) while the body runs; yields the lease id."""

    lease = _post("/v1/acquire/adhoc", {"holder": f"4done-{job}", "vram_mb": vram_mb(job), "owner_pid": os.getpid()})
    try:
        yield lease["id"]
    finally:
        try:
            _post("/v1/release", {"lease_id": lease["id"]}, timeout=30.0)
        except ConfigurationError as exc:  # the janitor ends it when this process exits
            LOGGER.warning("could not release GPU lease %s: %s", lease["id"], exc)
