# 0009 PyTorch's reserved memory is limited to the card's free memory on Windows

- Status: active
- Date: 2026-12-26

## Context

The first real run (24 views, RTX 3090, Windows) took 5 to 6 minutes a denoising step; upstream's table gives 5.48 minutes
for a whole 6-view run of 4 steps on the same card. The card read 16 GB/s over PCIe and had 95 MB free. PyTorch says
"expandable_segments not supported on this platform": without them the FFN buffer (5.5 GiB for 7 packed views) fragments
the cache, and Windows swaps the excess to system memory instead of refusing it.

## Options considered

1. Do nothing: rejected, a 24-view run would take over two hours.
2. Run the FFN in slices (bit-identical on one block): rejected as the fix, it still reserves more than the card has. As an
   addition it saves about 14 % and changes a vendored model file; not worth leaving upstream for.
3. Run in WSL, where expandable segments may work: not tried; a second environment for what one call solves.
4. A limit of free memory minus 512 MiB for every visible card, on Windows only (chosen).

## Decision

`fdanyone.orchestrator.limit_cuda_memory()` runs in `inference()` under the lease of decision 0001, after the allocator is
configured and before a model is loaded. At the limit PyTorch empties and reuses its own cache.

## Failure modes

| Failure | Handling |
| --- | --- |
| Another program takes memory after the start | the run may swap again and slow down; the lease asks for 23000 MB so that nothing leased does this |
| The model needs more than the limit | PyTorch raises out of memory at once, instead of a run that crawls for hours |
| Linux | unchanged, expandable segments are used there |

## Proof

- `tests/test_orchestrator.py`: `test_windows_never_lets_pytorch_reserve_more_than_the_card_has_free` (the limit per card,
  Linux left alone, no card) and `test_inference_configures_the_allocator_from_the_lease_before_the_pipeline_import` (the
  limit is set before the pipeline). Run with `python -m unittest discover -s tests`.
- Measured 2026-12-26 on an RTX 3090 with torch 2.8.0+cu128: one denoising call, real weights, made-up inputs, 7 to 22
  blocks timed and scaled to the 30 blocks of a step, other CPU work running:

| Packed views | FFN | Limit | Reserved | In use | Step |
| --- | --- | --- | --- | --- | --- |
| 7 | whole | no | 30.6 GiB | 19.5 GiB | 328 s |
| 7 | in slices | no | 25.5 GiB | 19.5 GiB | 87 s |
| 7 | whole | yes | 21.7 GiB | 19.5 GiB | 87 s |
| 7 | in slices | yes | 21.1 GiB | 19.5 GiB | 76 s |
| 8 | whole | yes | 22.2 GiB | 20.4 GiB | 101 s |
| 8 | in slices | yes | 22.1 GiB | 20.4 GiB | 87 s |

## Revisit when

PyTorch supports expandable segments on Windows, or a run reports out of memory with less than 20.5 GiB in use.
