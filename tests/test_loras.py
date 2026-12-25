"""Tensor names of LoRAs, which every site and trainer writes in its own way."""

import pytest

import lora_names


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("transformer.blocks.0.attn.to_q.lora_A.weight", ("blocks.0.attn.to_q", "down")),
        ("diffusion_model.blocks.0.attn.to_q.lora_up.weight", ("blocks.0.attn.to_q", "up")),
        ("base_model.model.blocks.0.attn.to_q.lora_B.default.weight", ("blocks.0.attn.to_q", "up")),
        ("blocks.0.attn.to_q.alpha", ("blocks.0.attn.to_q", "alpha")),
        ("double_blocks.0.processor.qkv_lora2.down.weight", ("double_blocks.0.txt_attn.qkv", "down")),
    ],
)
def test_finds_layer_and_matrix(key, expected):
    assert lora_names.parts_of(key) == expected


def test_leaves_other_tensors_alone():
    assert lora_names.parts_of("blocks.0.attn.to_q.weight") is None
