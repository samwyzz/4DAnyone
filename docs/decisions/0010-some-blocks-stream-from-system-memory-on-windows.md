# 0010 Some transformer blocks stream from system memory on Windows

- Status: active
- Date: 2026-12-26

## Context

With the limit of decision 0009 the first real 12-view run ended with "CUDA out of memory" at the start of the target stage
(6 views packed with the source and four references, 8 in all): 19.10 GiB in use, 1.25 GiB asked for, 22.29 GiB allowed,
and 2.49 GiB lost in fragments of the cache. That is the case 0009 names under "Revisit when".

## Options considered

1. Do nothing: rejected, every run with target views can fail there, by chance of fragmentation.
2. A higher limit (less headroom): rejected, 0.55 GiB were missing and the headroom is 0.5 GiB; beyond it Windows swaps.
3. Run the FFN in slices: rejected as the fix. It shrinks the largest buffer but not what is in use (20.4 GiB either way,
   decision 0009), so the margin stays a matter of luck, and it edits a vendored model file.
4. Fewer views per group: rejected, six is the method's fixed group size.
5. Keep some of the 30 blocks in system memory and copy each onto the card before it runs (chosen). A block is 0.38 GiB and
   takes 3.2 s to run, so the copy does not show in the time.

## Decision

`Denoiser.prepare_on_device` keeps the last 12 blocks in pinned system memory (`fdanyone/model/block_streaming.py`), on
Windows and on cards of at most 24 GiB only. They share one place on the card. Elsewhere nothing changes: Linux has
expandable segments.

## Failure modes

| Failure | Handling |
| --- | --- |
| Streaming changes the pictures | it cannot: same weights, same order; compared bit by bit on the card and in the tests |
| The weights are streamed before the Turbo LoRA is in | the order is fixed in `prepare_on_device` and tested |
| `prepare_on_device` runs twice | streamed once, tested |
| Not enough system memory for 4.5 GiB pinned | PyTorch raises at the start of the run, before any denoising |
| Someone runs blocks in parallel or trains | not supported; the function's text says so. Workers on several cards each stream their own copy |

## Proof

- `tests/test_block_streaming.py` (CPU): same bits on repeated calls, one shared place, other layouts refused, when it is on,
  once and after the LoRA. Run with `python -m unittest discover -s tests`.
- Measured 2026-12-26 on an RTX 3090 with real weights and made-up inputs, 8 packed views, under the limit of 0009:

| Streamed blocks | In use, peak | Reserved | A block |
| --- | --- | --- | --- |
| 0 | 20.38 GiB | 22.17 GiB | 3.40 s |
| 6 | 18.51 GiB | 21.52 GiB | 3.39 s |
| 12 | 16.26 GiB | 21.81 GiB | 3.22 s |

- One view with one source, plain against 6 streamed blocks, on the card: the same bits.

## Revisit when

PyTorch supports expandable segments on Windows, or a run with it still reports out of memory.
