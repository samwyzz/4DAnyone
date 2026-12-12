# 0001 GPU jobs take a lease from the GPU orchestrator

- Status: active (extended by 0003: the lease is now the local half of `place()`)
- Date: 2026-12-12

## Context

Inference (`inference.py`, also run by the Space's worker), reconstruction and rendering (`reconstruct.py`) load models on the
24 GB card that other apps share (llama-server, ComfyUI, tabbyAPI). Nothing told the daemon or the other apps who held the GPU
(census: `fdanyone/device.py:57` only probes it with `nvidia-smi`). The platform's orchestrator (`hyperfueld`, TP-DEC-020) is the
one authority: admission on real NVML numbers, eviction of idle batch services, a janitor that ends a lease whose owner died.

## Options considered

1. An ad-hoc lease taken in process (`POST /v1/acquire/adhoc`, `owner_pid` = the process) around the GPU call and released after
   (chosen). One small standard-library module, `fdanyone/orchestrator.py`; the inference and Space paths share it because the
   Space's worker calls `inference()`.
2. `hyperfuel run -- python inference.py ...` from the user or the Space: the Job Object would be nice, but it moves the rule out of
   the code (a direct `python inference.py` would skip it), and the Space already owns its process tree (`space/jobs.py`). Rejected.
3. A registry profile with `acquire`: a profile is a service the daemon starts; these are one-shot CLI jobs. Rejected.
4. Run unleased when the daemon is down: rejected, a job the daemon does not know is invisible to admission.

## Decision

Option 1. `gpu_lease("inference" | "reconstruct" | "render")` wraps `run_pipeline` in `inference()`, `run` in `reconstruct()` and
`render_video` in `render()`. No daemon or no room is a `ConfigurationError` with the daemon's message (the CLIs print it as
`error: ...`); `--help` and argument errors never touch the daemon. The daemon is found at `HYPERFUEL_ORCH_URL` (default
`http://127.0.0.1:18900`). The declared VRAM (22000, 12000 and 6000 MB) is an admission number, overridable with
`FDANYONE_VRAM_MB_<JOB>`. Not leased: `reconstruct.py view` (the viewer's shared-port machinery is Linux only, `viewer/shared.py`),
the Space's `available_gpus` probe (no allocation) and multi-GPU runs beyond the daemon's one `gpu_index` (one lease covers the run).

## Consequences

- Smoke 2026-12-12 on the RTX 3090 (real hyperfueld 0.3.0, the real `inference()` lease path with a stand-in pipeline that held 2 GiB
  on the GPU, because a full inference is minutes): lease `4done-inference` 22000 MB with the process pid showed in the daemon status
  during the job, peak 2541 MiB, `leases after: []`, VRAM back at the 224 MiB floor. A real inference was not run: the three VRAM
  numbers are estimates until the GPU smoke run (STATUS next item 1) measures them.
- 22000 MB means a run is refused while a realtime service (an LLM) holds VRAM: free the card first (`hyperfuel stop <service>`).
- Tests: `tests/test_orchestrator.py` (10) against a fake daemon: owner pid, release on failure, denial and daemon-down messages,
  the three call sites, `--help` without a daemon.

## Revisit when

The orchestrator layer ships a Python client or a measured run differs from its declared VRAM by more than 20 %.
