"""Names of LoRA layers for Ideogram 4.6."""

import pytest

import ideogram_loras


@pytest.mark.parametrize(
    ("layer", "name"),
    [
        ("attention.to_out.0", "transformer.layers.{block}.attention.to_out.0.lora_A.weight"),
        ("attention.to_out.0", "diffusion_model.layers.{block}.attention.o.lora_A.weight"),
        ("attention.to_out.0", "lora_unet_layers_{block}_attention_o.lora_down.weight"),
        ("feed_forward.w1", "lora_unet_layers_{block}_feed_forward_w1.lora_down.weight"),
    ],
)
def test_knows_the_names_of_every_tool(layer, name):
    names = [f"layers.{{block}}.{item}" for item in ideogram_loras.BLOCK_LAYERS[layer]]

    assert name in ideogram_loras.patterns(names, peft="lora_A.weight", kohya="lora_down.weight")


def test_splits_the_fused_layer_in_order():
    class Rows(list):
        @property
        def shape(self):
            return (len(self),)

    rows = Rows(["q1", "q2", "k1", "k2", "v1", "v2"])

    assert [ideogram_loras.third(index)(rows) for index in range(3)] == [["q1", "q2"], ["k1", "k2"], ["v1", "v2"]]
