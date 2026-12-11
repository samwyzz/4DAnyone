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

## TEST-01 Tests never touch the GPU
Set `CUDA_VISIBLE_DEVICES=""` before torch is imported, never load a model or download weights. Reason: the GPU is
shared with other work and weights are tens of GB. Guard: the first lines of `tests/test_characterization.py`.
