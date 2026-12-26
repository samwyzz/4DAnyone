<!--
GUIDANCE (stripped before Claude sees it). One row per decision record docs/decisions/NNNN-<slug>.md, newest last.
- Status is `active` or `superseded by NNNN`. Only `active` rows are injected at session start (first 15), so keep
  titles short and the affected paths concrete (directories or files the decision governs).
- verify-agent-docs fails when a record file has no row here. Row format (keep the pipes):
  | 0001 | Use SQLite for the cache | active | src/cache/ |
-->
# Decisions

Reasoned records of the directional choices in this project (storage, dependencies, architecture, tooling, policy). Read the
record before changing what it covers. Copy `0000-template.md` to start one; write it before the change, not after.

| No | Title | Status | Affected paths |
| --- | --- | --- | --- |
| 0001 | GPU jobs (inference, reconstruct, render) take a lease from the GPU orchestrator | active | fdanyone/orchestrator.py, inference.py, reconstruct.py |
| 0002 | The lease goes through the hyperfuel-orchestrator-py client, not an own HTTP copy | active | fdanyone/orchestrator.py, requirements.txt |
| 0003 | GPU jobs are placed with place(): local first, cloud once an image exists, never refused for size | active | fdanyone/orchestrator.py, inference.py, reconstruct.py, requirements.txt |
| 0004 | The job is always private_vetted and capped; NoImage replaces the local_only stopgap | active | fdanyone/orchestrator.py, requirements.txt |
| 0005 | Dependencies are locked with `uv pip compile` (requirements*.lock, hashes) | active | requirements.txt, requirements-gui.txt, requirements-4dgs.txt, requirements*.lock |
| 0006 | Model files and example clips are placed by hyperfuel-assets v0.1.2, not by `snapshot_download` | active | fdanyone/download.py, fdanyone/model_assets.py, fdanyone/assets.json, requirements.txt |
| 0007 | The Space's inference worker is started by hyperfuel-media's run_engine, not an own Popen | active | fdanyone/space/jobs.py, fdanyone/space/worker.py, requirements.txt |
| 0008 | Result publication and video IO come from the Hyperfuel media layer; amended 2026-12-25: the lease names the GPU | active | fdanyone/output_directory.py, fdanyone/video.py, fdanyone/orchestrator.py, requirements.txt |
| 0009 | PyTorch's reserved memory is limited to the card's free memory on Windows | active | fdanyone/orchestrator.py, inference.py |
| 0010 | Twelve of the 30 transformer blocks stream from system memory on Windows cards of at most 24 GiB | active | fdanyone/model/block_streaming.py, fdanyone/model/loader.py |
