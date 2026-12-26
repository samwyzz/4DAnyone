"""The sharpest time step of every generated view, saved as a still with the camera that saw it.

Azimuth is given as seen on the picture: which side of the person the camera sees, 0 front, 90 the person's left,
270 the person's right. The camera ring of this method counts the other way (its yaw +90 stands on the person's right:
``geometry/cameras.py`` with the front direction of ``skeleton/pipeline.py``). Elevation is the layer pitch
(positive: the camera looks down).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fdanyone.errors import FourDAnyoneError


def body_azimuth(yaw_degrees: float) -> float:
    return (-yaw_degrees) % 360.0


def sharpness(rgb: np.ndarray) -> float:
    """Variance of the Laplacian of the grey picture."""
    grey = rgb.astype(np.float32).mean(axis=2)
    laplacian = grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:] - 4.0 * grey[1:-1, 1:-1]
    return float(laplacian.var())


def save_stills(run_dir: str | Path, destination: str | Path) -> list[dict]:
    """Write ``destination/NN.png`` for every camera of ``run_dir`` and ``destination/views.json`` describing them."""
    import av

    run = Path(run_dir)
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    cameras = json.loads((run / "cameras.json").read_text(encoding="utf-8"))["cameras"]
    records = []
    for camera in cameras:
        best: tuple[float, int, np.ndarray] | None = None
        with av.open(str(run / camera["video"])) as container:
            for index, frame in enumerate(container.decode(video=0)):
                rgb = frame.to_ndarray(format="rgb24")
                score = sharpness(rgb)
                if best is None or score > best[0]:
                    best = (score, index, rgb)
        if best is None:
            raise FourDAnyoneError(f"View {camera['camera_id']} has no frames: {run / camera['video']}")
        name = f"{int(camera['camera_id']):02d}.png"
        _write_png(out / name, best[2])
        records.append(
            {
                "file": name,
                "azimuth": body_azimuth(float(camera["yaw"])),
                "elevation": float(camera["pitch"]),
                "frame": best[1],
                "sharpness": round(best[0], 2),
            }
        )
    temporary = out / ".views.json.tmp"
    temporary.write_text(json.dumps({"views": records}, indent=1), encoding="utf-8")
    temporary.replace(out / "views.json")  # written last: its presence means every still is whole
    return records


def _write_png(path: Path, rgb: np.ndarray) -> None:
    import av

    codec = av.CodecContext.create("png", "w")
    codec.width, codec.height, codec.pix_fmt = rgb.shape[1], rgb.shape[0], "rgb24"
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
    path.write_bytes(b"".join(bytes(packet) for packet in [*codec.encode(frame), *codec.encode(None)]))
