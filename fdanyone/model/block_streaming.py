"""Keep some transformer blocks in system memory and copy each onto the card right before it runs (decision 0010)."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from torch import nn


STREAMED_BLOCKS = 12  # of 30, 0.38 GiB each; frees 4.1 GiB of the card, costs no measurable time (decision 0010)


def blocks_to_stream(device: str | torch.device, *, platform: str = sys.platform) -> int:
    """How many blocks to keep in system memory: some on Windows cards of at most 24 GiB, none elsewhere."""
    import torch

    from fdanyone.orchestrator import LOW_MEMORY_GPU_MAX_MB

    if platform != "win32" or torch.device(device).type != "cuda":
        return 0
    small = torch.cuda.get_device_properties(device).total_memory <= LOW_MEMORY_GPU_MAX_MB * 1024**2
    return STREAMED_BLOCKS if small else 0


def stream_blocks(blocks: Sequence[nn.Module], device: str | torch.device) -> None:
    """Give identical ``blocks`` one shared place on ``device``; their weights stay in system memory.

    Call it once, after the weights are final. The blocks must run one after another and only for inference: a block's
    parameters on the card are valid from its own start to the start of the next streamed block. The copy is queued in the
    order of the computation, so it needs no waiting, and the results have the same bits as without streaming.
    """
    import torch

    if not blocks:
        return
    tensors = [[*block.parameters(), *block.buffers()] for block in blocks]
    shapes = [[(t.shape, t.dtype) for t in of_block] for of_block in tensors]
    if any(s != shapes[0] for s in shapes):
        raise ValueError("Only blocks with the same layout can share one place on the card.")
    device = torch.device(device)
    place = [torch.empty(t.shape, dtype=t.dtype, device=device) for t in tensors[0]]
    for block, of_block in zip(blocks, tensors, strict=True):
        home = []
        for tensor, shared in zip(of_block, place, strict=True):
            kept = tensor.data.to("cpu", copy=True)
            home.append(kept.pin_memory() if device.type == "cuda" else kept)
            tensor.data = shared
        block.register_forward_pre_hook(_loader(home, place))


def _loader(home: list[torch.Tensor], place: list[torch.Tensor]):
    def load(_module, _args) -> None:
        for kept, shared in zip(home, place, strict=True):
            shared.copy_(kept, non_blocking=True)

    return load
