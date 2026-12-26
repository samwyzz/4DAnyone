"""One video in, N views of the person out.

    python scripts/views.py --video clip.mp4 --out runs/me --views 12
    python scripts/views.py --check            # what is missing, without touching the GPU
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from fdanyone import model_assets  # noqa: E402
from fdanyone.assets import BIREFNET_DIR, BIREFNET_FILES, MODEL_FILES, SMPLX_MODEL  # noqa: E402
from fdanyone.errors import AssetError, FourDAnyoneError  # noqa: E402

SMPLX_PAGE = "https://smpl-x.is.tue.mpg.de/"


def default_model_dir() -> str:
    local = REPOSITORY / "models"
    return str(local if local.is_dir() else model_assets.models_root())


def problems(model_dir: str, gvhmr_root: str, video: str | None) -> list[str]:
    """Everything that would stop a run, one plain sentence each. Reads files only; never downloads."""
    models = Path(model_dir).expanduser().resolve()
    found = []
    if video is not None and not Path(video).is_file():
        found.append(f"The video does not exist: {video}")
    if not (Path(gvhmr_root) / "hmr4d" / "__init__.py").is_file():
        found.append(f"GVHMR is not checked out at {gvhmr_root}: run `git submodule update --init third_party/GVHMR`.")
    for relative in (*MODEL_FILES, *(f"{BIREFNET_DIR}/{name}" for name in BIREFNET_FILES)):
        if not (models / relative).is_file():
            found.append(f"Model file missing: {models / relative}. Run `python scripts/download_model.py`.")
            continue
        try:
            model_assets.ensure(relative)  # the file is there: this only asks whether its licence is accepted
        except model_assets.LicenceRefused:
            licence = model_assets.manifest()[relative]["licence"]["id"]
            found.append(
                f"Licence {licence} is not accepted yet ({relative}); accepting it is the owner's decision, see docs/views.md."
            )
        except AssetError as exc:
            found.append(" ".join(str(exc).split()))
    if not (models / SMPLX_MODEL).is_file():
        found.append(
            f"SMPL-X body model missing: {models / SMPLX_MODEL}. Get models_smplx_v1_1.zip from {SMPLX_PAGE} "
            "(your account and licence), then run `python scripts/download_smplx.py --archive_path <zip>`."
        )
    return found


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", help="a single person, little camera movement, 121 frames or more")
    parser.add_argument("--out", help="a new folder: run/ (the videos), stills/ (with --stills)")
    parser.add_argument("--views", type=int, default=12, help="total views; views per elevation times elevations, a multiple of 6")
    parser.add_argument("--elevations", type=int, nargs="+", default=[15], help="camera pitches, -15 to 45 (positive looks down)")
    parser.add_argument("--start_time", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stills", action="store_true", help="also save the sharpest frame of every view")
    parser.add_argument("--check", action="store_true", help="only report what is missing; no GPU")
    parser.add_argument("--json", action="store_true", help="with --check: print {\"problems\": [...]}")
    parser.add_argument("--model_dir", default=None)
    parser.add_argument("--gvhmr_root", default=str(REPOSITORY / "third_party" / "GVHMR"))
    args = parser.parse_args(argv)
    args.model_dir = args.model_dir or default_model_dir()
    if not args.check and not (args.video and args.out):
        parser.error("--video and --out are required (or use --check)")
    if args.views % len(args.elevations) or args.views % 6 or args.views <= 0:
        parser.error("--views must be a multiple of 6 and divide evenly over the elevations")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    found = problems(args.model_dir, args.gvhmr_root, args.video)
    if args.check:
        if args.json:
            print(json.dumps({"problems": found}))
        else:
            print("\n".join(found) if found else "Ready: every file is there and every licence is accepted.")
        return 1 if found else 0
    if found:
        print("\n".join(f"error: {line}" for line in found), file=sys.stderr)
        return 1

    out = Path(args.out).resolve()
    if (out / "run").exists():
        print(f"error: {out / 'run'} already exists; choose a new --out.", file=sys.stderr)
        return 1
    from inference import inference  # takes the GPU lease itself

    from fdanyone.stills import save_stills

    try:
        inference(
            video_path=str(Path(args.video).resolve()),
            output_dir=str(out / "run"),
            views_per_layer=args.views // len(args.elevations),
            layer_pitches=args.elevations,
            start_time=args.start_time,
            seed=args.seed,
            model_dir=args.model_dir,
            gvhmr_root=args.gvhmr_root,
        )
        if args.stills:
            save_stills(out / "run", out / "stills")
    except FourDAnyoneError as exc:
        print(f"error: {' '.join(str(exc).split())}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
