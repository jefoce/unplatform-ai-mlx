"""LoRAs for Ideogram 4.6. mflux 0.25 loads them for Ideogram 4 only, whose layers have other names."""

# Layer in mflux: the names files use for it. Those made for ComfyUI say `o` for the output of attention.
BLOCK_LAYERS = {
    "attention.to_q": ("attention.to_q",),
    "attention.to_k": ("attention.to_k",),
    "attention.to_v": ("attention.to_v",),
    "attention.to_out.0": ("attention.to_out.0", "attention.o"),
    "feed_forward.w1": ("feed_forward.w1",),
    "feed_forward.w2": ("feed_forward.w2",),
    "feed_forward.w3": ("feed_forward.w3",),
    "adaln_modulation": ("adaln_modulation",),
}

# Files for ComfyUI keep these three as one layer, in this order.
FUSED = "attention.qkv"
FUSED_PARTS = ("attention.to_q", "attention.to_k", "attention.to_v")

OTHER_LAYERS = (
    "input_proj",
    "ref_latent_proj",
    "llm_cond_proj",
    "adaln_proj",
    "t_embedding.mlp_in",
    "t_embedding.mlp_out",
    "final_layer.linear",
    "final_layer.adaln_modulation",
)

PREFIXES = ("transformer.", "diffusion_model.")


def patterns(names, *, peft, kohya):
    """The full names of one matrix, as diffusers and ComfyUI write them, and as kohya does."""
    full = [f"{prefix}{name}.{peft}" for prefix in PREFIXES for name in names]

    return full + [f"lora_unet_{name.replace('.', '_')}.{kohya}" for name in names]


def third(index):
    """One of three outputs that lie one below the other."""
    return lambda rows: rows[index * (rows.shape[0] // 3) : (index + 1) * (rows.shape[0] // 3)]


def targets():
    from mflux.models.common.lora.mapping.lora_mapping import LoRATarget

    def target(layer, names, up_transform=None):
        return LoRATarget(
            model_path=layer,
            possible_up_patterns=patterns(names, peft="lora_B.weight", kohya="lora_up.weight"),
            possible_down_patterns=patterns(names, peft="lora_A.weight", kohya="lora_down.weight"),
            possible_alpha_patterns=patterns(names, peft="alpha", kohya="alpha"),
            up_transform=up_transform,
        )

    block = "layers.{block}."

    return [
        *(target(block + layer, [block + name for name in names]) for layer, names in BLOCK_LAYERS.items()),
        *(target(block + layer, [block + FUSED], third(index)) for index, layer in enumerate(FUSED_PARTS)),
        *(target(layer, [layer]) for layer in OTHER_LAYERS),
    ]


def apply(model, *, paths, scales):
    """Adds them to a loaded model as separate layers. Its class has no argument for LoRAs."""
    from mflux.models.common.lora.mapping.lora_loader import LoRALoader

    LoRALoader.load_and_apply_lora(
        lora_mapping=targets(),
        transformer=model.transformer,
        lora_paths=paths,
        lora_scales=scales,
        bake_lora=False,
    )
