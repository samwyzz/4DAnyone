# 0006 Model files and example clips are placed by hyperfuel-assets (v0.1.2), not by `snapshot_download`

- Status: active
- Date: 2026-12-12
- Decided by: Hyperfuel TP-DEC-021 (assets lane), coverage matrix cell `4done/assets` (MISSING); same integration as live-portrait-audio `41ce9a1` and intelligence-engine `b946417`.

## Context

`fdanyone/download.py` fetched every checkpoint, BiRefNet file and example clip with `huggingface_hub.snapshot_download` into
the repo-relative `models/` and `data/`: no sha256, no licence check (the weights carry per-file licences, among them
CC BY-NC-SA 4.0, a GVHMR research/non-profit licence and AGPL-3.0), 15 GB inside a checkout, and a cache redirection of its
own. The layer pins each file to a commit and a sha256, checks the licence before any network call, places the file under the
machine's models root and writes it atomically. Adding it also adds `hyperfuel-paths` (the layer is a Node CLI found under the
`runtimes` root; the root comes from `machine.json`, as in live-portrait-audio).

## Options considered

1. Manifest `fdanyone/assets.json` + the layer CLI, placement under `<models>\4done\<repo layout>`, `models/` kept as a
   junction to it (chosen): same relative layout, so every resolver, the GVHMR links and `--model_dir` keep working.
2. Change the default `model_dir` to the placed folder everywhere. Rejected: about 15 call sites and CLI defaults of an
   upstream fork for no gain; the junction and `link_into` give the same result.
3. Keep `snapshot_download`, add sha256 checks of our own. Rejected: it is the duplicate the layer exists to remove (no licence
   gate, no placement, huggingface_hub cache layout).
4. Leave the example clips out of the manifest. Rejected: the coverage cell stays MISSING and the clips would keep an
   unpinned downloader. They are pinned too (root `data`, Pexels licence; it is not on the layer's permissive list, so it
   needs a one-time acceptance).

## Decision

Option 1. `fdanyone/model_assets.py` runs the CLI of the tag in `.hyperfuel-assets.tag` and maps exit 4 to `LicenceRefused`
(an `AssetError`). `download.py` places every file with `ensure` (licence gate, then verify or download) and exposes it at
`<model_dir>/<relative>` (`link_into`: nothing when it already is that file, else hard link, else symlink, never an overwrite).
Pins were taken from the hub's LFS metadata at the commits already frozen in `fdanyone/assets.py`; the 14 local model files
were hashed and equal the pins (45 s), then moved to `D:\models\4done` with a junction left at `models/`.

SMPL-X (`smplx/SMPLX_NEUTRAL.npz`) is in the manifest with licence `smpl-x-license` (`gated`, `commercial: false`) so that the
gate refuses it: exit 4 before any network call, tested with the real CLI. Its pin is the sentinel of 64 zeros because the
official download is an authenticated POST of a zip and no sha256 of the licensed file is known; `model_assets.ensure` refuses
an unpinned entry before the CLI runs, so even an accepted licence cannot fetch a login page. The owner's licensed install
(`scripts/download_smplx.py`, own credentials, interactive acceptance) is unchanged and is the only way SMPL-X arrives.

Licences are not accepted by this change. Entries needing acceptance (`cc-by-nc-sa-4.0` Turbo LoRA, `gvhmr-research-non-profit`,
`sapiens2-license`, `pexels`) make `ensure` fail with the exact flag until the owner sets `HYPERFUEL_ASSETS_ACCEPT=<ids>` or
accepts once on the CLI; that is the layer working as designed, and it applies to files already on disk too.

## Failure modes

- Licence not accepted: exit 4 with the flag to pass, surfaced as `AssetError`; nothing is downloaded.
- Gated repo or missing token (exit 5), network, hash or disk errors (exit 1): `AssetError` with the CLI's message.
- Node or the CLI checkout missing: the checkout is cloned from the tag once; no `node` gives a named `AssetError`.
- A different file already at `<model_dir>/<relative>`: refused, never overwritten (`link_into`).
- `models/` is a real folder on another volume: hard link fails, symlink needs privilege on Windows: `AssetError` that names
  the placed folder to use as `model_dir`.
- A layer re-download replaces the inode: a stale hard link is then a different file and is refused, not silently reused.

## Proof

`tests/test_model_assets.py` (CPU, no network, the real pinned CLI against a fake `machine.json`): the gated SMPL-X entry exits 4
and a stub HTTP server on loopback sees zero requests; an ungated asset already placed resolves to its path with no request;
a wrong file is not trusted; `link_into` cases; manifest consistent with `fdanyone/assets.py` (every file, repo, commit) with real
pins everywhere except SMPL-X; `download.py` has no `snapshot_download`. Coverage re-scan: `4done/assets` reads `ok`.
