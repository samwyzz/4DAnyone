"""Execute the ordinary inference entrypoint in an owned, cancellable process.

Started by `JobManager` through `hyperfuel_media.run_engine` (engine-worker contract version 1): argument 1 is the `job.json`
the layer wrote (`params` = the inference options), progress stays in `status.json` beside it, and the last stdout line is the
contract's `result` line. Everything else printed here (tracebacks, tqdm) is a log line to the parent.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import traceback
from pathlib import Path

from hyperfuel_media import worker as contract


def write_status(path: Path, message: str, fraction: float, **fields) -> None:
    """Readers always see one complete status document."""

    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"message": message, "fraction": fraction, **fields}) + "\n")
    temporary.replace(path)


class ProgressHandler(logging.Handler):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    def emit(self, record: logging.LogRecord) -> None:
        write_status(self.path, record.getMessage(), float(record.fraction))


def main(job_path: str) -> int:
    # Avoid oversubscribing a shared workstation during video preparation (was set by the parent before the layer).
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    status = Path(job_path).with_name("status.json")
    logger = logging.getLogger("fdanyone.progress")
    logger.setLevel(logging.INFO)
    handler = ProgressHandler(status)
    logger.addHandler(handler)
    try:
        from inference import inference

        options = contract.load_job(["worker", job_path])["params"]
        summary = inference(**options)
        write_status(status, "Inference complete", 1.0, summary=summary)
    except Exception as exc:
        write_status(status, str(exc) or type(exc).__name__, 0.0, error=True)
        traceback.print_exc()
        contract.result(ok=False, error=str(exc) or type(exc).__name__)
        return 1
    finally:
        logger.removeHandler(handler)
    contract.result(ok=True, data={"summary": summary})
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
