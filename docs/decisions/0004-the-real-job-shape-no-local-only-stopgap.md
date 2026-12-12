# 0004 The job is always private_vetted; NoImage replaces the local_only stopgap

- Status: active (refines the job shape of 0003)
- Date: 2026-12-12

## Context

Decision 0003 sent `privacy: local_only` when no engine image was configured, because `hyperfuel-orchestrator-py` v0.4.0
validated `engine.image` for every job that was not `local_only`. It was recorded as a stopgap waiting for the layer root fix.
v0.4.1 is that fix: `place()` needs no `engine.image` for a local placement, and when the cloud is chosen with no image it
raises `NoImage` (a `PlacementRefused`, code `no_image`) before any hold.

## Options considered

1. Keep `local_only` without an image: rejected. It forbids cloud placement by construction, so the project's job differs
   from the one it will send once a registry exists, and `local_only_cannot_run` hides the real reason.
2. Send the real job (`private_vetted`, capped, `engine` only with an image) and map `NoImage` (chosen).
3. Check for an image in the project before calling `place()`: rejected, the layer owns the refusal and knows when the cloud
   is actually needed.

## Decision

Option 2. `job_spec` always sends `privacy: private_vetted` and `cap_nusd`; the `engine` block only when
`FDANYONE_CLOUD_IMAGE` is set. `_refusal` maps `NoImage` to the loud error "cloud placement needs a published engine image: owner
approval for a registry pending, Hyperfuel decision 0013" (with the layer's reason, and "start hyperfueld" when the daemon is
unreachable). `requirements.txt` pins v0.4.1.

## Failure modes

- Layer older than 0.4.1: a job without an image is refused `invalid_job` even locally; surfaces as the generic refusal error.
  The pin prevents it; the lock fixes the commit.
- Spend: with no image no cloud launch is possible (`NoImage` precedes any hold); with an image the cap bounds it.
- Daemon down: `NoImage` with `daemon_unreachable` becomes the "start hyperfueld" message.

## Proof

`tests/test_orchestrator.py` (34 tests): the no-image job is private_vetted, capped, has no engine block and no keys profile;
busy, no-fit and daemon-down refusals (`NoImage`) give the loud error and nothing runs; the real `place()` against a fake CLI
accepts the shape. Live smoke on the daemon 0.4.0 recorded in docs/STATUS.md.
