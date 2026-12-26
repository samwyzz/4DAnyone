# A video in, N views out

```
python scripts/views.py --check                       # what is missing; no GPU
python scripts/views.py --video clip.mp4 --out runs/me --views 12 --stills
```

Output: `<out>/run/` (the usual result: `videos/NN.mp4`, `cameras.json`) and, with `--stills`, `<out>/stills/NN.png` plus
`views.json` (sharpest frame of each view, `azimuth` as seen on the picture: 0 front, 90 the person's left, 270 the
person's right; `elevation` positive when the camera looks down).

## Settings that matter

| Setting | Effect |
| --- | --- |
| `--views` | Total views, a multiple of 6 (`views_per_layer` in `inference.py` is this divided by the elevations). |
| `--elevations` | Camera pitches, -15 to 45. |
| frames | Fixed at 121 (`fdanyone/config.py`, the length the method was released with); there is no setting, so stills cost a whole clip. A source that cannot fill 121 frames fails. |
| memory | About 22 GB of CUDA memory (README, measured upstream); 704x1280 per view. On Windows PyTorch is held to what the card has free (decision 0009). A lease is taken from `hyperfueld`. |

## What has to be there

`--check` names each missing file. Two things only the owner can do:

- SMPL-X: get `models_smplx_v1_1.zip` from https://smpl-x.is.tue.mpg.de/ and run
  `python scripts/download_smplx.py --archive_path <zip>`.
- Licences of the model files (Sapiens2, GVHMR, the Turbo LoRA's CC BY-NC-SA): read them, then accept them yourself with
  `HYPERFUEL_ASSETS_ACCEPT=<id>`. Nothing in this repository accepts one.
