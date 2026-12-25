"""Another decoder for the last step of an image: the one that turns the finished latents into pixels."""

import re

# Names in the small file for Qwen-Image 2.1, and what they are called in the model.
QWEN_NAMES = [
    (re.compile(pattern), name)
    for pattern, name in (
        (r"^conv2\.", "post_quant_conv."),
        (r"^decoder\.conv1\.", "decoder.conv_in."),
        (r"^decoder\.head\.0\.", "decoder.norm_out."),
        (r"^decoder\.head\.2\.", "decoder.conv_out."),
        (r"^decoder\.middle\.0\.", "decoder.mid_block.resnets.0."),
        (r"^decoder\.middle\.1\.", "decoder.mid_block.attentions.0."),
        (r"^decoder\.middle\.2\.", "decoder.mid_block.resnets.1."),
        (r"\.upsamples\.(\d)\.upsamples\.3\.", r".up_blocks.\1.upsampler."),
        (r"\.upsamples\.(\d)\.upsamples\.(\d)\.", r".up_blocks.\1.resnets.\2."),
        (r"\.residual\.0\.", ".norm1."),
        (r"\.residual\.2\.", ".conv1."),
        (r"\.residual\.3\.", ".norm2."),
        (r"\.residual\.6\.", ".conv2."),
        (r"\.shortcut\.", ".conv_shortcut."),
    )
]

# The rest of a file reads pictures, and that part stays the one of the model.
DECODING = ("decoder.", "post_quant_conv.")


def qwen_name(name):
    for pattern, replacement in QWEN_NAMES:
        name = pattern.sub(replacement, name)

    return name


def krea(weights):
    from mflux.models.common.weights.mapping.weight_mapper import WeightMapper
    from mflux.models.krea2.weights.krea2_weight_mapping import Krea2WeightMapping
    from mlx.utils import tree_flatten

    return dict(tree_flatten(WeightMapper.apply_mapping(weights, Krea2WeightMapping.get_vae_mapping())))


def qwen(weights):
    from mflux.models.qwen21.weights.qwen_image21_weight_definition import QwenImage21WeightDefinition

    is_small = "decoder.conv1.weight" in weights
    read = QwenImage21WeightDefinition.vae_weight

    if not is_small:
        return {key: read(key, value) for key, value in weights.items()}

    # It keeps an axis for time, which is always 1 here.
    flat = {key: value.squeeze(2) if value.ndim == 5 else value for key, value in weights.items()}

    return {qwen_name(key): read(key, value) for key, value in flat.items()}


# Package of mflux: how it renames the published weights.
READERS = {"krea2": krea, "qwen21": qwen}

# Decoding a whole picture takes 8 GB more per megapixel here. In tiles it looks the same: the mean
# difference is 0.05 of 255 levels, measured. Other models show the tiles, so they decode it whole.
TILED = {"krea2"}


def prepare(model, family, path):
    """Puts the decoder of this file in place, and tiles the decoding where nobody can see it."""
    if family in TILED:
        from mflux.models.common.vae.tiling_config import TilingConfig

        model.tiling_config = TilingConfig()

    if path is not None:
        replace(model.vae, family, path)


def replace(vae, family, path):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from inputs import InputError

    if family not in READERS:
        raise InputError("This model has no other decoder")

    old = {key: value for key, value in tree_flatten(vae.parameters()) if key.startswith(DECODING)}
    new = READERS[family](mx.load(path))

    if any(key not in new or new[key].shape != value.shape for key, value in old.items()):
        raise InputError("This decoder was made for another model")

    vae.load_weights([(key, new[key].astype(value.dtype)) for key, value in old.items()], strict=False)
