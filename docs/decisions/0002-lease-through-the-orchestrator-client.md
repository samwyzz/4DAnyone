# 0002 The GPU lease goes through the hyperfuel-orchestrator-py client

- Status: active (changes the "one small standard-library module" part of decision 0001; the rule stays)
- Date: 2026-12-12

## Context

Decision 0001 chose an ad-hoc lease taken in process. `fdanyone/orchestrator.py` carried its own urllib calls, URL discovery
(`HYPERFUEL_ORCH_URL` only) and error mapping, a copy of what live-portrait-audio and intelligence-engine also wrote. The platform
released one client for all three: `hyperfuel-orchestrator-py` (hyperfuel decision 0012, tag `hyperfuel-orchestrator-py-v0.1.1`).

## Options considered

1. Use the client's `lease(vram_mb=, name=)` and keep only 4done's own parts: the VRAM table, the `FDANYONE_VRAM_MB_*` overrides
   and the mapping of the client's errors to `ConfigurationError` (chosen). The client also finds the daemon through `config.toml`
   like the CLI does, which the copy did not.
2. Keep the copy: rejected (three copies drifted already, and a daemon API change would be fixed three times).

## Decision

Option 1, pinned by git tag in `requirements.txt` (no committed path override). `gpu_lease(job)` still yields the lease id and still
refuses to run the job without a lease. Behaviour unchanged: owner pid is this process, a failed release only warns (logger
`hyperfuel_orchestrator`), denial and a missing daemon are `ConfigurationError`. `tests/test_orchestrator.py` is unchanged apart from the logger name.

## Consequences

The project venv needs the package (`uv pip install -r requirements.txt`). A newer client is a one-line tag bump.

## Revisit when

A GPU job needs the daemon's queue: then `lease()` takes `wait=` (the ad-hoc wait is client-side polling today).
