# 4done

The owner's fork of 4DAnyone (ant-research, Apache-2.0): monocular video to multiview video and 4D Gaussian reconstruction.
Python 3.11, PyTorch 2.8 (cu128), Fire CLIs (`inference.py`, `reconstruct.py`), a local Gradio UI (`app.py`, package
`fdanyone/space/`), upstream code vendored. Needs a 24 GB CUDA GPU for real runs; this repo's checks never use one.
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
- A real run needs `hyperfueld` (GPU orchestrator >= 0.3.0) running: `inference()`, `reconstruct()` and `render()` take a lease via `fdanyone/orchestrator.py` (the `hyperfuel-orchestrator-py` client, decision 0002) and refuse to start without one (rule GPU-01, decision 0001). `--help` does not need it.
- The pre-commit hook must pass and is never bypassed (no `--no-verify`).
- Commit only your own files (`git add <paths>`, never `-A`); the owner may have uncommitted edits in `main`.

## Gotchas

- `.claude/` is gitignored except `.claude/skills/` and `.claude/rules/` (the rest may hold private provenance).
- `output_dir` must not exist: `AtomicResultDirectory` refuses to mix runs; `lock_output` keeps a `.<name>.lock` sidecar that is never deleted.
- `torch.cuda.is_available()` is True on this PC; it does not allocate, but nothing may create tensors on `cuda` in tests.
