# 0008 Result publication and video IO come from the Hyperfuel media layer

- Status: active
- Date: 2026-12-25

## Context

Hyperfuel decisions 0024 ("one scope, one layer") and 0039: output locking, staged and atomic publication, hashing and
verified video IO are job plumbing that belongs to the media layer. The reconstruction engine stays this product's own.
The web page stays as a thin front end until a shared media studio replaces it (owner, 2026-12-25).

## Options considered

1. Keep the local copies: a second implementation of the same crash-safety rules, diverging from the layer's.
2. Move canonical decoding and sampling too: rejected, that is this product's inference contract, not shared plumbing.
3. Move only publication and verified encode/decode (chosen).
4. Also move CUDA device selection (`fdanyone/device.py`): not possible yet; a placement and a lease name no GPU index and
   no total memory, so the device could not be chosen from them.

## Decision

`fdanyone/io.py` is deleted; callers import `hyperfuel_media.files`, passing this product's error type where it raises.
`OutputDirectory` is this product's layout on `StagedDirectory`. `fdanyone/video.py` keeps canonical sampling and binds
`hyperfuel_media.video` to `VideoContractError`. Needs `hyperfuel-media[video]` 0.2.0.

## Failure modes

| Failure | Handling |
| --- | --- |
| Run killed mid-publication | the `.publishing` mark lets the next run clear only its own partial entries; metadata is last |
| Second run on one output | refused by the sidecar lock |
| Broken or short encode | written beside the target, decoded and counted, then renamed; a failure leaves no file |
| Layer pin moved without a lock | `tests/test_lock.py` fails; all three locks are recompiled with decision 0005's commands |

Behaviour differences: H.264 output is now decoded once to check its frame count (extra decode time); the refusal for a
finished output reads "Output already exists" (was "4DAnyone output already exists").

## Proof

`python -m unittest discover -s tests` (67 tests, run against the unreleased layer through PYTHONPATH, 2026-12-25); layer
tests `layers/media/python/tests/test_files_placing.py` and `test_video.py`. Not yet run: an inference on the GPU.

## Consequences

`requirements.txt` pins media 0.2.0 with the `video` extra; the locks are compiled from the released tag.

## Revisit when

The media studio replaces the web page. (The other trigger, a placement naming its GPU, happened: see below.)

## Amendment 2026-12-25: the lease names the GPU, `device.py` is gone

hyperfuel-orchestrator 0.7.0 puts `gpu {index, uuid, name, total_mb}` on a lease (Hyperfuel decision 0035), so this
product stops choosing a card (option 4).

- `gpu_lease` yields the leased GPU and, unless the caller named devices, sets `CUDA_VISIBLE_DEVICES` to its UUID before
  CUDA starts (workers inherit it). `gpu_ids`, or a `device` other than `cuda`, stays the user's own choice.
- Low-VRAM settings come from the lease's `total_mb`, not from `nvidia-smi`. The allocator setup, `gpu_ids` validation
  and single-device selection that remain are in `fdanyone/orchestrator.py`.
- Rejected: keeping a local probe for older daemons (a second source of truth that can disagree with the lease);
  `torch.cuda.set_device(gpu.index)` (NVML and CUDA order cards differently).

| Failure | Handling |
| --- | --- |
| Daemon older than 0.7.0 | refused, asking to upgrade `hyperfueld`; lease released |
| `CUDA_VISIBLE_DEVICES` hides the leased card | refused with both values; lease released |
| CUDA already initialised over several cards | refused: the restriction would not apply |

Behaviour differences: on a machine with several GPUs a run without `gpu_ids` uses the leased card only; low-VRAM mode
follows the leased card, not the smallest named one. A named device can still differ from the leased card (as before).
Proof: `tests/test_orchestrator.py::LeasedGpuTests` (74 tests, unreleased layers through PYTHONPATH, CPU). Not run on a GPU.
`requirements.txt` pins orchestrator-py 0.5.0 (locks compiled from the release); it needs `hyperfueld` 0.7.0, so merge after the daemon upgrade.
