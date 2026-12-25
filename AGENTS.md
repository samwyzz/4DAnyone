# 4done

The owner's fork of 4DAnyone (ant-research, Apache-2.0): monocular video to multiview video and 4D Gaussian reconstruction.
Python 3.11, PyTorch 2.8 (cu128), Fire CLIs (`inference.py`, `reconstruct.py`), a local Gradio UI (`app.py`, package
`fdanyone/space/`), upstream code vendored. Real runs are placed by the machine's GPU orchestrator: local first on the shared CUDA card (about 22 GB for inference), cloud through `place()` once an engine image exists (decision 0003); this repo's checks never use a GPU.
Non-commercial parts: GVHMR (submodule), SMPL/SMPL-X and the model weights; see `docs/THIRD_PARTY_NOTICES.md`.

## Read first

1. [docs/STATUS.md](docs/STATUS.md): done, in progress, next, blocked, open questions. Update it at the end of every session.
2. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): layer rules and why, where new things go.
3. The project skill `extend-4done` (`.claude/skills/extend-4done/SKILL.md`): recipes.
4. [docs/decisions/INDEX.md](docs/decisions/INDEX.md): reasoned records of directional choices.

## Commands

Python is the project venv (`.venv`, Python 3.11, in the main checkout; worktrees borrow it, see the hook).

- Tests (CPU only, about 1 s): `.venv/Scripts/python.exe -I -m unittest discover -s tests` (no pytest in the venv)
- CLI help (CPU): `.venv/Scripts/python.exe inference.py --help`, same for `reconstruct.py`
- All checks the commit hook runs: `sh .githooks/pre-commit`
- Real inference or the Gradio app load models on the GPU: never from checks, tests or agents without the GPU token.

## Conventions

- First-party code is `fdanyone/` outside `vendor/`; `fdanyone/vendor/` and `third_party/` are upstream, do not restyle them.
- The inference pipeline never imports `fdanyone/space/` (UI) or `fdanyone/reconstruction/` generation code (rule ARCH-01).
- Tests set `CUDA_VISIBLE_DEVICES=""` before importing torch (rule TEST-01).
- A real run is placed by the orchestrator (`hyperfuel-orchestrator-py` v0.5.0 `place()`, decisions 0002 to 0004; the lease names the GPU (amendment of 2026-12-25 in decision 0008); the lease owner is this process, passed as `owner_pid`): `inference()`, `reconstruct()` and `render()` call `gpu_lease(job, unit)` in `fdanyone/orchestrator.py`, which places local first (a lease from `hyperfueld`, waiting up to `FDANYONE_MAX_WAIT_S` for a busy GPU) and never starts the work unplaced (rule GPU-01, decision 0001). Cloud needs `FDANYONE_CLOUD_IMAGE` (no registry yet: owner approval pending, Hyperfuel decision 0013); without it a job that cannot run locally in time fails with that specific error and is never dropped silently. `--help` does not need the daemon.
- Model files and example clips are placed by `hyperfuel-assets` v0.1.2 (manifest `fdanyone/assets.json`, `fdanyone/model_assets.py`, decision 0006) into `<models root>/4done` (`models/` is a junction to it); never add a downloader. Licences needing acceptance (non-commercial, SMPL-X) are refused by the layer until the owner accepts (`HYPERFUEL_ASSETS_ACCEPT=<id>`); SMPL-X is never downloaded, only installed with `scripts/download_smplx.py`.
- The pre-commit hook must pass and is never bypassed (no `--no-verify`).
- Commit only your own files (`git add <paths>`, never `-A`); the owner may have uncommitted edits in `main`.

## Gotchas

- `.claude/` is gitignored except `.claude/skills/` and `.claude/rules/` (the rest may hold private provenance).
- Output locking and atomic publication come from `hyperfuel_media.files` (decision 0008): a reconstruction's `output_dir` must not exist (`AtomicDirectory` refuses to mix runs), and `lock_output` keeps a `.<name>.lock` sidecar that is never deleted.
- `torch.cuda.is_available()` is True on this PC; it does not allocate, but nothing may create tensors on `cuda` in tests.
