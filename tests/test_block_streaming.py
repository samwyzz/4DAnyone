"""Streaming blocks from system memory changes where the weights are, never the result (decision 0010). CPU only."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from fdanyone.model import block_streaming  # noqa: E402
from fdanyone.model.block_streaming import STREAMED_BLOCKS, blocks_to_stream, stream_blocks  # noqa: E402
from fdanyone.model.loader import Denoiser  # noqa: E402

GIB = 1024**3


class Block(nn.Module):
    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.layer = nn.Linear(width, width)
        self.register_buffer("shift", torch.randn(width))

    def forward(self, x):
        return torch.tanh(self.layer(x)) + self.shift


class Model(nn.Module):
    def __init__(self, blocks: int = 9) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(blocks))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def places(blocks) -> set[int]:
    return {block.layer.weight.data_ptr() for block in blocks}


class StreamBlocksTests(unittest.TestCase):
    def test_the_result_has_the_same_bits_on_every_call_and_the_blocks_share_one_place(self):
        model, x = Model(), torch.randn(3, 8)
        with torch.inference_mode():
            plain = model(x)
            stream_blocks(model.blocks[4:], "cpu")
            self.assertEqual((len(places(model.blocks[4:])), len(places(model.blocks[:4]))), (1, 4))
            for _ in range(2):  # the second call starts with the last block's weights in the shared place
                self.assertTrue(torch.equal(model(x), plain))

    def test_blocks_of_another_layout_are_refused_and_left_alone(self):
        blocks = [Block(8), Block(4)]
        before = [b.layer.weight.clone() for b in blocks]
        with self.assertRaisesRegex(ValueError, "same layout"):
            stream_blocks(blocks, "cpu")
        self.assertTrue(all(torch.equal(b.layer.weight, w) for b, w in zip(blocks, before, strict=True)))

    def test_only_a_small_card_on_windows_streams(self):
        for platform, total_gib, count in (("win32", 24, STREAMED_BLOCKS), ("win32", 32, 0), ("linux", 24, 0)):
            with self.subTest(platform=platform, total_gib=total_gib):
                card = SimpleNamespace(total_memory=total_gib * GIB)
                with mock.patch.object(torch.cuda, "get_device_properties", return_value=card):
                    self.assertEqual(blocks_to_stream("cuda:0", platform=platform), count)
        self.assertEqual(blocks_to_stream("cpu", platform="win32"), 0)

    def test_the_denoiser_streams_once_after_the_turbo_weights_are_in(self):
        def fuse(model, _path):
            with torch.no_grad():
                for block in model.blocks:
                    block.layer.weight.mul_(2)

        model, x = Model(), torch.randn(3, 8)
        expected = Model()
        expected.load_state_dict(model.state_dict())
        fuse(expected, None)
        denoiser = Denoiser(model=model, scheduler=None, dtype=torch.float32, turbo_lora_path=Path("lora"))
        with (
            mock.patch("fdanyone.model.turbo_lora.fuse_turbo_lora", side_effect=fuse) as fused,
            mock.patch.object(block_streaming, "blocks_to_stream", return_value=5),
            torch.inference_mode(),
        ):
            denoiser.prepare_on_device("cpu")
            denoiser.prepare_on_device("cpu")
            self.assertTrue(torch.equal(model(x), expected(x)))
        self.assertEqual((fused.call_count, len(places(model.blocks[4:]))), (1, 1))
        self.assertEqual(len(model.blocks[-1]._forward_pre_hooks), 1)


if __name__ == "__main__":
    unittest.main()
