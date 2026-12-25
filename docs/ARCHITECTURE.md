# Architecture

What the code cannot tell you: layer rules and why, where new things go.

## 1. Layers

```
inference.py / reconstruct.py / app.py   entry points (Fire CLIs, Gradio launcher)
        |                    |
fdanyone/pipeline.py     fdanyone/space/ (UI, job queue, subprocess worker)   -> calls inference.py as a subprocess
        |
fdanyone/model, motion, skeleton, geometry, foreground, video, views, assets, config, errors, orchestrator
fdanyone/reconstruction/ (4DGS, own CUDA kernels)   fdanyone/nerfstudio/ (export)   fdanyone/vendor/ (upstream code)
```

Rules: the inference pipeline never imports the UI; the UI starts inference in an owned subprocess (`space/worker.py`,
`space/jobs.py`, started by `hyperfuel_media.run_engine`, decision 0007) so a cancel, a closed Space or a dead parent kills the whole tree; `reconstruction/` does not import the generation runtime. Guard: ARCH-01 in `.claude/rules/layers.md`, and `tests/` import modules without the UI.

## 2. Where things live

- `fdanyone/geometry/`: camera and crop geometry.
- `fdanyone/model/`: 4DAnyone model loading and stage inference (turbo LoRA, tiling, multi-view routing).
- `fdanyone/motion/`: GVHMR motion recovery (non-commercial upstream, the submodule `third_party/GVHMR`).
- `fdanyone/skeleton/`: MHR70 projection and Goliath40 conditioning renderer.
- `fdanyone/reconstruction/`: native 4D Gaussian reconstruction (densification, losses, viewer, CUDA kernels).
- `fdanyone/nerfstudio/`: Nerfstudio dataset export.
- `fdanyone/space/`: optional local Gradio UI (`ui.py`, `server.py`), `jobs.py` job queue with process-tree ownership, `monitor.py`, `gpus.py`.
- `fdanyone/vendor/`: redistributed third-party inference code with notices.
- `fdanyone/*.py` top level: `pipeline` orchestration, `assets` pinned Hugging Face revisions and where files sit in a model folder, `model_assets` + `assets.json` (every model file and example clip placed by hyperfuel-assets, pinned and licence-gated, decision 0006), `download` (calls it; no downloader of its own), `output_directory` (this product's layout on the media layer's staged publication; locks, atomic directories, hashing and verified video IO are `hyperfuel_media`, decision 0008), `config` (frozen method settings), `orchestrator` (GPU placement through `hyperfuel-orchestrator-py` `place()`: local lease first, cloud once an engine image is configured; needs `hyperfueld` for local runs), `errors`, `cli` (Fire argument check).
- `scripts/`: download and Nerfstudio helper scripts. `tests/`: CPU characterization tests. `docs/`: user docs and licence notices.
- Data, not code: `data/`, `models/`, `outputs/`, `third_party/` (submodule), `.toolchain/`, `.venv/`.

## 3. Decisions and why

| Decision | Reason | Rejected alternative |
| --- | --- | --- |
| Model files pinned to one immutable Hugging Face revision (`fdanyone/assets.py`) | reproducible results | floating `main` |
| Outputs built beside the destination and renamed (`hyperfuel_media.files.AtomicDirectory`, decision 0008) | no half-written results after a crash | writing in place |
| Process-tree ownership in `space/jobs.py` | cancel must free VRAM | killing only the root process |
| GPU jobs are placed by the orchestrator, local lease first and cloud through `place()` (`fdanyone/orchestrator.py`, docs/decisions/0001, 0003) | the card is shared; admission needs the daemon to see every job; work that does not fit locally goes to the cloud, never dropped | running unplaced when the daemon is down; `hyperfuel run` around the CLI; refusing on a full card |
| Characterization tests are stdlib `unittest` | the project venv has no pytest and adding one changes the pinned environment | pytest |

## 4. Invariants

- Tests and checks never use a GPU (`CUDA_VISIBLE_DEVICES=""`; `tests/test_characterization.py`).
- A result directory appears complete or not at all (`tests/test_characterization.py::AtomicDirectoryTests`).
- Inference, reconstruction and render are placed before they run (a local lease held while they run, released also on failure) and do not start unplaced (`tests/test_orchestrator.py`).
- Two inference runs cannot write the same output (`OutputLockTests`).

## 5. Where new things go

A pipeline stage: `fdanyone/model/` or its own package imported by `pipeline.py`, with a CPU test in `tests/`. A CLI option: the function signature in `inference.py` (Fire reads it) plus `cli.check_arguments` stays untouched. A UI control: `fdanyone/space/`. Recipes: skill `extend-4done`.
