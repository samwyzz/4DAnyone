# Status

As of 2026-12-12, branch `hyperfuel-docs` (worktree `repo/worktrees/hyperfuel-docs`). **Update this file at the end of every session.**

## Done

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
