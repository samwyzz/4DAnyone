"""Model files and example clips through hyperfuel-assets (manifest `fdanyone/assets.json`), never a downloader of our own.

The layer (Hyperfuel `layers/assets`) checks the licence of an entry before any network call, then downloads from the pinned
source into `<models root>/4done/...` (examples: `<data root>/4done/examples/...`), verifies size and sha256 and renames into
place. This module only runs its CLI (the release named in `.hyperfuel-assets.tag`, checked out under the machine's
`runtimes` root) and maps its exit codes to `AssetError`:

  4  the licence is not accepted (non-commercial, gated, or not on the layer's permissive list): never downloaded; accept it
     with `HYPERFUEL_ASSETS_ACCEPT=<licence id>` or `--accept-licence`, which is the owner's decision
  5  a gated Hugging Face repo and no token

SMPL-X is in the manifest only so that it is refused: its licence is gated and unaccepted, and the official download needs the
owner's login (`fdanyone.download.download_smplx`), so the layer can never fetch it.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from hyperfuel_paths import root as _machine_root

from fdanyone.errors import AssetError

REPOSITORY = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).resolve().with_name("assets.json")
SMPLX_ID = "smplx/SMPLX_NEUTRAL.npz"
UNPINNED = "0" * 64


class LicenceRefused(AssetError):
    """The layer's licence gate refused an asset (exit 4); it was not downloaded."""


def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["assets"]


def models_root() -> Path:
    """The folder that holds every model file of this project in the repository layout (`<models>/4done`)."""
    return Path(_machine_root("models")) / "4done"


def cli() -> Path:
    tag = (REPOSITORY / ".hyperfuel-assets.tag").read_text(encoding="utf-8").strip()
    runtimes = Path(os.environ.get("HYPERFUEL_RUNTIMES") or _machine_root("runtimes"))
    path = runtimes / "hyperfuel-assets" / tag / "layers" / "assets" / "node" / "bin" / "hyperfuel-assets.mjs"
    if not path.exists():
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", tag, "https://github.com/samwyzz/hyperfuel.git", str(path.parents[4])],
                       check=True, timeout=300, env=env)
    return path


def _run(verb: str, asset_id: str, timeout: int) -> Path:
    command = ["node", str(cli()), verb, asset_id, "--manifest", str(MANIFEST)]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise AssetError("node is not on PATH: hyperfuel-assets is a Node CLI") from None
    if done.returncode == 0:
        return Path(done.stdout.strip())
    message = f"hyperfuel-assets {verb} {asset_id}: exit {done.returncode}: {done.stderr.strip()}"
    raise (LicenceRefused if done.returncode == 4 else AssetError)(message)


def where(asset_id: str) -> Path:
    """Where the layer places `asset_id` (no network, no licence check)."""
    return _run("where", asset_id, timeout=60)


def ensure(asset_id: str) -> Path:
    """The verified file at its place; downloaded only when absent or different from the pin, and only if its licence passes.

    An entry without a real pin (SMPL-X) is refused here before the CLI runs: even with its licence accepted, the layer would
    fetch a login page and fail the hash, and a pin of zeros must never be treated as one."""
    if manifest()[asset_id]["sha256"] == UNPINNED:
        raise LicenceRefused(f"{asset_id} has no pinned sha256 and its licence-gated download needs the owner's login, so it is never fetched: install it with scripts/download_smplx.py")
    return _run("ensure", asset_id, timeout=7200)


def link_into(placed: Path, destination: Path) -> Path:
    """Make `destination` the placed file for consumers that read a model folder of their own (`--model_dir`).

    Nothing to do when it already is that file (the default `models` folder is a junction to the placed one). Otherwise a hard
    link (no privilege, same volume), else a symlink; a different file there is an error, never overwritten."""
    if destination.exists() or destination.is_symlink():
        if destination.exists() and destination.samefile(placed):
            return destination
        raise AssetError(f"{destination} is not the verified file placed at {placed}; move it away so the placed one can be linked")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(placed, destination)
    except OSError:
        try:
            destination.symlink_to(placed)
        except OSError as exc:
            raise AssetError(f"cannot link {placed} into {destination}: {exc}. Use the placed folder {models_root()} as model_dir") from None
    return destination


def ensure_into(asset: str, model_dir: Path, relative: str) -> Path:
    """Ensure `asset` and expose it as `<model_dir>/<relative>`; returns that path."""
    return link_into(ensure(asset), Path(model_dir) / relative)
