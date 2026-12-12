---
paths:
  - "fdanyone/**/*.py"
  - "tests/**/*.py"
---

# Layer and test rules

## ARCH-01 Generation code never imports the UI
`fdanyone/pipeline.py` and the model packages must not import `fdanyone.space`; the UI runs inference as an owned
subprocess. `fdanyone/reconstruction/` does not import the generation runtime. Reason: importing the UI must not be
needed to run inference headless, and a cancelled job must free VRAM by ending a process tree. Guard: `tests/` import the core modules without the UI.

## GPU-01 A GPU job is placed by the orchestrator
`inference()`, `reconstruct()` and `render()` wrap their GPU work in `fdanyone.orchestrator.gpu_lease(job, unit)`, which places local first and holds the lease while the work runs; cloud goes through `place()` once `FDANYONE_CLOUD_IMAGE` exists. A new entry point that loads a model needs one too, with its job added to `VRAM_MB`. No path that runs without a placement, and none that drops work because it does not fit one local GPU (a refusal is a specific error). Reason: the card is shared and the daemon can only admit what it sees. Guard: `tests/test_orchestrator.py`. Decisions 0001, 0003.

## TEST-01 Tests never touch the GPU
Set `CUDA_VISIBLE_DEVICES=""` before torch is imported, never load a model or download weights. Reason: the GPU is
shared with other work and weights are tens of GB. Guard: the first lines of `tests/test_characterization.py`.
