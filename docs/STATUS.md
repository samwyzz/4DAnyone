# Status

As of 2026-12-12, branch `hyperfuel-place` (worktree `repo/worktrees/place`). **Update this file at the end of every session.**

## Done

- Placement (2026-12-12, decision 0003): `gpu_lease(job, unit)` calls `hyperfuel-orchestrator-py` v0.4.0 `place()`: local lease first (waits `FDANYONE_MAX_WAIT_S`, default 300 s, for a busy GPU), cloud only with `FDANYONE_CLOUD_IMAGE` (private_vetted, capped). No image: the job is `local_only` and a job that cannot run locally in time fails with "cloud placement needs a published engine image: owner approval for a registry pending, Hyperfuel decision 0013". Idempotency key per unit of work. Inference VRAM 22000 -> 23000 MB (upstream 3090 benchmark, not measured here). 34 CPU tests with a fake `place()` and a fake cloud CLI. Smoke on the live daemon 0.4.0: real `inference.py` took local leases (events lease:79 and lease:80, both released, `leases: []`, 0 cloud instances); the engine then stopped at the missing SMPL-X licence.
- Orchestrator client (2026-12-12, decision 0002): `fdanyone/orchestrator.py` no longer carries its own HTTP code; `gpu_lease` is the `hyperfuel-orchestrator-py` client (v0.4.0 now) (pinned in `requirements.txt`; install it into the venv with `uv pip install -r requirements.txt`), the VRAM table and the ConfigurationError mapping stay.
- GPU orchestrator (branch `hyperfuel-orchestrator`, decision 0001): `inference()`, `reconstruct()` and `render()` hold an ad-hoc lease from `hyperfueld` (`fdanyone/orchestrator.py`, owner pid, released on exit or failure) and refuse to start when the daemon is down or denies room. Smoke 2026-12-12 with a stand-in pipeline on the real lease path: 22000 MB lease visible in the daemon, peak 2541 MiB, released, VRAM back to the 224 MiB floor. 10 new CPU tests against a fake daemon. VRAM numbers are estimates (a real inference was not run); `reconstruct.py view` is not leased.
- CPU characterization tests (14, stdlib unittest, about 0.5 s): module imports without CUDA, frozen config and profile validation, Fire argument check, `inference.py --help` and `reconstruct.py --help`, `lock_output`, `AtomicResultDirectory`, JSON/hash/remove helpers. Run with the project venv.
- Agent docs, `.gitattributes` (LF baseline), pre-commit (docs check, LF check, tests).

## In progress

- Nothing.

## Next

1. Install SMPL-X (owner licence), then a GPU-lane smoke run of `inference.py --views_per_layer=6` on the bundled example to measure the real VRAM (needs the GPU token; the declared 23000 MB is an estimate).
2. Cloud for real: a registry for the engine image and an object store for inputs and outputs (owner approval, Hyperfuel decision 0013), then set `FDANYONE_CLOUD_IMAGE` and add input upload and output collection in `gpu_lease`; ask the orchestrator layer to let `place()` accept a missing image for a local placement.
3. If a shared process supervisor appears in the orchestrator, replace the job tree handling in `fdanyone/space/jobs.py` (census: same job as ExTab's `proc.rs`).

## Blocked

- Real inference and the VRAM measurement: SMPL-X (licensed download) is not installed. Cloud runs: registry and object store pending the owner.

## Open questions for the owner

- `fdanyone/download.py` has an uncommitted edit in `main` that is not part of this work; it was left untouched.

## Backlog (not planned)

- A `hyperfuel-paths` integration for `models/` and `outputs/` (today relative paths); not done because the repo is a fork meant to stay close to upstream.
