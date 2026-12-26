# Status

As of 2026-12-12, branch `hyperfuel-assets` (worktree `worktrees/hyperfuel-assets`). **Update this file at the end of every session.**

## Done

- Memory limit on Windows (2026-12-26, decision 0009): the first real run swapped card memory to system memory, 328 s a denoising step; now 87 s on an RTX 3090 (measured with the real weights and made-up inputs). The first full run with it made the proposal views and then ran out of memory at the target views.
- Block streaming on Windows (2026-12-26, decision 0010): 12 of 30 blocks wait in system memory; the target stage needs 16.3 GiB instead of 20.4, in the same time and with the same bits. Measured on that stage with made-up inputs; a full run with it is under way.

- One command for a video in, N views out (2026-12-26, branch `twin-standalone`): `scripts/views.py` (with `--check`, `--stills`), `fdanyone/stills.py` (sharpest frame per view; azimuth as seen on the picture), `docs/views.md`. CPU tests only, no GPU run. Used by the Hyperfuel twin layer.

- Released layers (2026-12-25, branch `wave1`, decision 0008): media 0.2.0, orchestrator-py 0.5.0, paths 0.3.0, ledger 0.2.0; the three locks recompiled (no third-party pin moved). CPU tests only, no GPU run. **Merge only after the live `hyperfueld` is 0.7.0** (the client refuses an older one), then in `main`: `uv pip sync requirements.lock --index-strategy unsafe-best-match`.

- hyperfuel-media v0.1.1 (2026-12-12, decision 0007, branch `media-jobs`): the Space's inference worker (`space/jobs.py::_run`) is started by `hyperfuel_media.run_engine` (worker bound to this process by a Job Object: cancel, a closed Space or a dead parent end the whole tree, grandchildren included; before, only the direct child on Windows). `space/worker.py` reads `job.json` and ends with the contract's `result` line; status.json still drives the monitor, `inference.log` is written by `RunLog` (tqdm bars redraw one line as before); no placer, because `gpu_lease` inside the worker is the single lease. Characterization first: 9 tests of the old runner (`tests/test_jobs.py`, committed on the old code), then 14 after the switch. Pins hyperfuel-media v0.1.1 and ledger v0.2.0; lock gained only `websockets` 17.4; `.python-version` 3.11. Tests 53 -> 67 (CPU). NOT run on a GPU: a real Space inference through the new path. Not moved (own steps, reported): `pipeline.py:123,166` and `space/body.py:101` workers. Install into the main `.venv` after merge: `uv pip install --no-deps` of the two layers and websockets 17.4 (done for this session's checks).

- hyperfuel-assets v0.1.2 and orchestrator-py v0.4.2 (2026-12-12, decision 0006): every checkpoint, BiRefNet file and example clip is placed by the layer from manifest `fdanyone/assets.json` (hub commit pins, sha256 equal to the 14 local files, per-file licences from the repo's LICENSE.md); `fdanyone/download.py` has no downloader left. The 14 model files (15 GB) moved to `D:\models\4done` (rename on D:, all `verify`-ed after); `models/` in the main checkout is a junction to it, the GVHMR hard links survived. SMPL-X is in the manifest only to be refused (gated, unaccepted licence: exit 4 before any request, proved with the real CLI and a request-counting stub; the entry is unpinned and the wrapper never runs it). `hyperfuel-paths` v0.2.0 added (runtimes and models roots). `place()` gets `owner_pid=os.getpid()` explicitly (0.4.2 requires every job to state its owner). Locks regenerated with decision 0005's commands; shared `.venv` synced. 53 CPU tests (was 36). **Owner action**: `ensure` now refuses licences that need acceptance (Turbo LoRA CC BY-NC-SA, GVHMR research/non-profit, Sapiens2, Pexels clips) until `HYPERFUEL_ASSETS_ACCEPT=<ids>` is set or the CLI is run once with `--accept-licence`; I did not accept any.

- Real job shape and lock (2026-12-12, decisions 0004 and 0005): pin `hyperfuel-orchestrator-py` v0.4.1. The `local_only` stopgap is gone: the job is always `private_vetted` and capped, with an `engine` block only when `FDANYONE_CLOUD_IMAGE` is set; `NoImage` (refused before any hold, only when the cloud is chosen) maps to the loud "cloud placement needs a published engine image" error. Smoke against the live daemon 0.4.0 through the real `place()` with the real job (render, 6000 MB, private_vetted, no engine): lease 85 (6000 MB) placed locally and released, `leases: []`, `hyperfuel-cloud list` 0 instances; the job sent was `{class batch, vram_mb 6000, privacy private_vetted, cap_nusd 5000000000, max_wait_s 300}`. The shared `.venv` was synced with `uv pip install --no-deps -r requirements-gui.lock` (36 tests pass there and in a venv built only from `requirements.lock`). Dependencies are locked: `requirements.lock` (base), `requirements-gui.lock`, `requirements-4dgs.lock` (hashes, torch 2.8.0+cu128 from the PyTorch index; install with `uv pip sync <lock> --index-strategy unsafe-best-match`). No yanked package found.
- Placement (2026-12-12, decision 0003): `gpu_lease(job, unit)` calls `hyperfuel-orchestrator-py` `place()`: local lease first (waits `FDANYONE_MAX_WAIT_S`, default 300 s, for a busy GPU), cloud only with `FDANYONE_CLOUD_IMAGE` (private_vetted, capped). No image: a job that cannot run locally in time fails with "cloud placement needs a published engine image: owner approval for a registry pending, Hyperfuel decision 0013". Idempotency key per unit of work. Inference VRAM 22000 -> 23000 MB (upstream 3090 benchmark, not measured here). 34 CPU tests with a fake `place()` and a fake cloud CLI. Smoke on the live daemon 0.4.0: real `inference.py` took local leases (events lease:79 and lease:80, both released, `leases: []`, 0 cloud instances); the engine then stopped at the missing SMPL-X licence.
- Orchestrator client (2026-12-12, decision 0002): `fdanyone/orchestrator.py` no longer carries its own HTTP code; `gpu_lease` is the `hyperfuel-orchestrator-py` client (v0.4.1 now) (pinned in `requirements.txt`, locked in `requirements.lock`), the VRAM table and the ConfigurationError mapping stay.
- GPU orchestrator (branch `hyperfuel-orchestrator`, decision 0001): `inference()`, `reconstruct()` and `render()` hold an ad-hoc lease from `hyperfueld` (`fdanyone/orchestrator.py`, owner pid, released on exit or failure) and refuse to start when the daemon is down or denies room. Smoke 2026-12-12 with a stand-in pipeline on the real lease path: 22000 MB lease visible in the daemon, peak 2541 MiB, released, VRAM back to the 224 MiB floor. 10 new CPU tests against a fake daemon. VRAM numbers are estimates (a real inference was not run); `reconstruct.py view` is not leased.
- CPU characterization tests (14, stdlib unittest, about 0.5 s): module imports without CUDA, frozen config and profile validation, Fire argument check, `inference.py --help` and `reconstruct.py --help`, `lock_output`, `AtomicResultDirectory`, JSON/hash/remove helpers. Run with the project venv.
- Agent docs, `.gitattributes` (LF baseline), pre-commit (docs check, LF check, tests).

## In progress

- Nothing.

## Next

1. Install SMPL-X (owner licence), then a GPU-lane smoke run of `inference.py --views_per_layer=6` on the bundled example to measure the real VRAM (needs the GPU token; the declared 23000 MB is an estimate).
2. Cloud for real: a registry for the engine image and an object store for inputs and outputs (owner approval, Hyperfuel decision 0013), then set `FDANYONE_CLOUD_IMAGE` and add input upload and output collection in `gpu_lease`.
3. If a shared process supervisor appears in the orchestrator, replace the job tree handling in `fdanyone/space/jobs.py` (census: same job as ExTab's `proc.rs`).

## Blocked

- Real inference and the VRAM measurement: SMPL-X (licensed download) is not installed. Cloud runs: registry and object store pending the owner.

## Open questions for the owner

- `fdanyone/download.py` has an uncommitted edit in `main` (a hard-link fallback in `_ensure_link` for Windows WinError 1314) that is not part of this work; it was left untouched, and `_ensure_link` is not changed here, so its owner can commit it on top of this branch (`git pull --rebase`) without a conflict. Accept the licences listed under Done to unblock real runs.

## Backlog (not planned)

- A `hyperfuel-paths` integration for `models/` and `outputs/` (today relative paths); not done because the repo is a fork meant to stay close to upstream.
