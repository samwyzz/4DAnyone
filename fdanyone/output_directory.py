"""This product's output layout on the media layer's staged publication (`hyperfuel_media.files.StagedDirectory`):
reusable motion beside a `.inference` workspace, generated artifacts published forward only, metadata last."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from hyperfuel_media.files import StagedDirectory

from fdanyone.errors import ConfigurationError, FourDAnyoneError
from fdanyone.run_request import REQUEST_FILE, read_run_request

if TYPE_CHECKING:
    from fdanyone.motion.result import MotionResult

_GENERATED = ("cameras.json", "skeletons", "videos", "metadata.json")


def read_output_metadata(directory: str | Path) -> dict:
    """Require the final commit marker before any reader consumes the output."""

    path = Path(directory) / "metadata.json"
    try:
        metadata = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise FourDAnyoneError(f"Output is incomplete or has invalid metadata: {path}.") from exc
    if not isinstance(metadata, dict):
        raise FourDAnyoneError(f"Output metadata must contain a JSON object: {path}.")
    return metadata


class OutputDirectory(StagedDirectory):
    """Stage output under an OS lock, retaining motion and unfinished work on failure."""

    def __init__(self, destination: str | Path):
        super().__init__(
            destination,
            generated=_GENERATED,
            directories=("gvhmr", "skeletons", "videos"),
            kept=("gvhmr",),
            extra=(REQUEST_FILE,),
            workspace=".inference",
            owner=".4danyone",
            check_marker=read_output_metadata,
            error=ConfigurationError,
        )
        self.motion_dir = self.destination / "gvhmr"

    def validate_available(self) -> None:
        """Also reject an unreadable run request of an unfinished output."""

        if (
            not self.destination.is_symlink()
            and self.destination.is_dir()
            and not os.path.lexists(self.destination / self.marker)
        ):
            read_run_request(self.destination)
        super().validate_available()

    def save_motion(self, motion: MotionResult) -> None:
        """Publish the complete motion pair once, independently of generation."""

        if os.path.lexists(self.motion_dir):
            raise ConfigurationError(f"Motion output already exists: {self.motion_dir}.")
        staged = motion.save(self.working / "gvhmr")
        staged.rename(self.motion_dir)
