# 0005 Dependencies are locked with `uv pip compile` (requirements*.lock, hashes)

- Status: active
- Date: 2026-12-12

## Context

`requirements.txt` has ranges (`numpy>=2,<3`, `torch>=2.8,<2.9`, ...) and no lock: two installs differ, nothing is
hash-checked, yanked releases go unnoticed. Owner standing order: no unpinned production dependencies. The project is a fork
of 4DAnyone; `README.md` installs with `pip install -r requirements.txt`.

## Options considered

1. `uv pip compile --generate-hashes` to committed lock files next to the requirements files; install with `uv pip sync`.
   Keeps the requirements files as the input and the upstream layout (chosen).
2. A uv project (`pyproject.toml` + `uv.lock`). Rejected: diverges from the upstream fork, and `torch==2.8.0+cu128` lives on the
   PyTorch index (a universal lock would pick other builds per platform).
3. `uv pip freeze` of the `.venv`. Rejected: no hashes, no proof the set resolves.

## Decision

Option 1, three locks for Windows / Python 3.11 with the CUDA 12.8 PyTorch index (the venv's torch is `2.8.0+cu128`):

    uv pip compile requirements.txt -o requirements.lock --generate-hashes --python-version 3.11 --python-platform windows --no-header --emit-index-url --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
    uv pip compile requirements.txt requirements-gui.txt -o requirements-gui.lock  (same flags)
    uv pip compile requirements.txt requirements-4dgs.txt -o requirements-4dgs.lock --python <venv python> --no-build-isolation  (gsplat is built from git and imports torch)

Install: `uv pip sync requirements.lock --index-strategy unsafe-best-match` (the GUI and 4DGS locks are supersets). The hyperfuel
layer is locked to the commit of its tag.

## Failure modes

- `unsafe-best-match` considers every index: the PyTorch index only hosts torch-family and a few mirror packages; only the
  versions in the hashed lock are installable, so a hostile newer upload cannot be chosen.
- Yanked release: uv prints "is yanked" at compile; none reported on 2026-12-12.
- gsplat (git commit, source build) has no hash; it is fixed by its commit.
- Platform: Windows only; the README's conda flow is unchanged.

## Proof

A venv built only from `requirements.lock` runs the suite (see docs/STATUS.md); `tests/test_lock.py` checks the locks agree
with the requirements files.
