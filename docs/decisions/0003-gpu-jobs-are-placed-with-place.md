# 0003 GPU jobs are placed with place(): local first, cloud once an image exists, never refused for size

- Status: active (extends 0001 and 0002: the lease is the local half of `place()`)
- Date: 2026-12-12

## Context

Owner standing order: compute is placed local first through the GPU orchestrator and in the cloud wherever local does not fit or
is needed; a capability is never dropped, deferred or gated because it does not fit one local GPU. Until now `gpu_lease()` took an
ad-hoc lease and refused on the daemon's 409 ("no fallback"), and the docs said the project "needs a 24 GB GPU". Hyperfuel decision
0013 added `hyperfuel_orchestrator.place(job)` (client v0.4.0): local lease, or a cloud run under a spend cap, or a typed refusal.
Not available yet (owner approval pending): a container registry for this project's engine image and an object store for inputs and
outputs, so a cloud placement cannot actually run 4done yet.

## Options considered

1. `gpu_lease(job, unit)` calls `place()` with a job built from the project's needs; local placement is the same lease held around
   the same in-process work (chosen).
2. Keep `lease()` and add the cloud later: rejected, it is the refuse-on-409 defect itself.
3. Send a placeholder image so `place()` accepts the job: rejected. `place()` validates `engine.image` for every job that is not
   `local_only`, even when it would place locally; a fake image would let a real cloud launch of a nonsense image spend money.
4. Make `place()` accept a missing image for local placement and refuse only at the cloud point: right in the layer, not done here
   (reported to the orchestrator lane). Until then option 1 below.

## Decision

Option 1. The job: `class: batch`, `vram_mb` from `VRAM_MB`, `max_wait_s` from `FDANYONE_MAX_WAIT_S` (default 300), a stable
`idempotency_key` per unit of work (`4done-<job>-sha256(unit)[:20]`, the unit being the input and output paths plus the run's
parameters). Without `FDANYONE_CLOUD_IMAGE` the job is `privacy: local_only` and `keys_profile=None`: place can never launch
anything or fetch the cloud key, waits `max_wait_s` for a busy GPU, and a refusal `local_only_cannot_run` is mapped to a
`ConfigurationError` that says "cloud placement needs a published engine image: owner approval for a registry pending, Hyperfuel
decision 0013" (with "start hyperfueld" when the daemon is unreachable). With an image the job is `private_vetted` (owner media:
vetted datacenter hosts only), `cap_nusd` from `FDANYONE_CLOUD_CAP_NUSD` (default 5 USD), `engine {image, cmd, max_minutes,
expected_s}`. A cap refusal (`OverCap`) and any other refusal become a ConfigurationError carrying the code; a `CloudResult` is
never returned to the caller silently: a failed run raises the client's PlacementError, a successful one raises "outputs cannot be
collected yet (object store pending)", with the run id and billed amount. The inference VRAM figure moves 22000 to 23000 MB: the
upstream benchmark on an RTX 3090 shows peak 21.55 allocated (`docs/inference_performance.md`, upstream's numbers, not measured
here), and 23040 is the most the daemon grants this card (24576 less its 1536 reserve).

## Failure modes

- Daemon down: local_only refused with `daemon_unreachable` -> "start hyperfueld". With an image, place goes to the cloud by policy.
- Busy GPU: place polls for `max_wait_s`; then the loud no-image error (or the cloud with an image).
- Process crash mid-run: the lease has `owner_pid`, the daemon's janitor ends it; a Python exception releases it in `__exit__`.
- A cloud timeout or lost answer: PlacementError/Timeout, retry with the same key (it is stable), check `hyperfuel-cloud list`.
- Cloud CLI or keys tool not installed: a named install error (`CliNotFound`), never a local-only fallback; the local_only path does
  not need the keys tool.

## Consequences

Local behaviour is the same engine and outputs, plus waiting for a busy card. Cloud is wired to the contract but cannot finish a job
until a registry and an object store exist (inputs are not uploaded, outputs are not collected). `requirements.txt` pins client v0.4.0
(no lock file in this project, so no lock check). Proof: `tests/test_orchestrator.py` (fake `place()` for local, busy policy, no image,
no fit, cap, other refusal codes, CLI missing, timeout, cloud result, crash release, stable keys, the three call sites; plus the real
`place()` against a fake hyperfuel-cloud script for the job contract). Smoke 2026-12-12 on the live daemon 0.4.0: the real
`inference.py` entry took local placements (daemon events `lease:79` and `lease:80`, adhoc 22000 MB, both `lease_end released`, status
`leases: []`, `hyperfuel-cloud list` 0 instances). No inference could run to completion: SMPL-X (licensed, owner registration) is not
installed, so the engine stopped at its asset check inside the lease, and the real VRAM of the engine is still not measured by us
(the card stayed at the 224 MiB floor).

## Revisit when

A registry and an object store exist (wire the image, input upload and output collection, and measure a real cloud run); the
orchestrator layer lets `place()` take a missing image for a local placement (then drop the `local_only` mapping); or SMPL-X is
installed and a real inference measures the VRAM.
