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

## GPU-01 A GPU job holds a lease from the orchestrator
`inference()`, `reconstruct()` and `render()` wrap their GPU work in `fdanyone.orchestrator.gpu_lease(job)`; a new entry point that loads a model needs one too, with its job added to `VRAM_MB`. No fallback that runs without a lease. Reason: the card is shared and the daemon can only admit what it sees. Guard: `tests/test_orchestrator.py::CallSiteTests`. Decision 0001.

## TEST-01 Tests never touch the GPU
Set `CUDA_VISIBLE_DEVICES=""` before torch is imported, never load a model or download weights. Reason: the GPU is
shared with other work and weights are tens of GB. Guard: the first lines of `tests/test_characterization.py`.
