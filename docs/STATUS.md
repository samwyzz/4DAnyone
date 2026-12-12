# Status

As of 2026-12-12, branch `hyperfuel-docs` (worktree `repo/worktrees/hyperfuel-docs`). **Update this file at the end of every session.**

## Done

- Orchestrator client (2026-12-12, decision 0002): `fdanyone/orchestrator.py` no longer carries its own HTTP code; `gpu_lease` is the `hyperfuel-orchestrator-py` v0.1.1 client (pinned in `requirements.txt`; install it into the venv with `uv pip install -r requirements.txt`), the VRAM table and the ConfigurationError mapping stay.
- GPU orchestrator (branch `hyperfuel-orchestrator`, decision 0001): `inference()`, `reconstruct()` and `render()` hold an ad-hoc lease from `hyperfueld` (`fdanyone/orchestrator.py`, owner pid, released on exit or failure) and refuse to start when the daemon is down or denies room. Smoke 2026-12-12 with a stand-in pipeline on the real lease path: 22000 MB lease visible in the daemon, peak 2541 MiB, released, VRAM back to the 224 MiB floor. 10 new CPU tests against a fake daemon. VRAM numbers are estimates (a real inference was not run); `reconstruct.py view` is not leased.
- CPU characterization tests (14, stdlib unittest, about 0.5 s): module imports without CUDA, frozen config and profile validation, Fire argument check, `inference.py --help` and `reconstruct.py --help`, `lock_output`, `AtomicResultDirectory`, JSON/hash/remove helpers. Run with the project venv.
- Agent docs, `.gitattributes` (LF baseline), pre-commit (docs check, LF check, tests).

## In progress

- Nothing.

## Next

1. A GPU-lane smoke run of `inference.py` on the bundled example (needs the GPU token; not done here).
2. If a shared process supervisor appears in the orchestrator, replace the job tree handling in `fdanyone/space/jobs.py` (census: same job as ExTab's `proc.rs`).

## Blocked

- Nothing.

## Open questions for the owner

- `fdanyone/download.py` has an uncommitted edit in `main` that is not part of this work; it was left untouched.

## Backlog (not planned)

- A `hyperfuel-paths` integration for `models/` and `outputs/` (today relative paths); not done because the repo is a fork meant to stay close to upstream.
