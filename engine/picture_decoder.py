"""Another decoder for the last step of an image: the one that turns the finished latents into pixels."""


def krea(weights):
    from mflux.models.common.weights.mapping.weight_mapper import WeightMapper
    from mflux.models.krea2.weights.krea2_weight_mapping import Krea2WeightMapping
    from mlx.utils import tree_flatten

    return dict(tree_flatten(WeightMapper.apply_mapping(weights, Krea2WeightMapping.get_vae_mapping())))


def qwen(weights):
    from mflux.models.qwen21.weights.qwen_image21_weight_definition import QwenImage21WeightDefinition

    return {key: QwenImage21WeightDefinition.vae_weight(key, value) for key, value in weights.items()}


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
    from mlx.utils import tree_flatten, tree_unflatten

    from inputs import InputError

    if family not in READERS:
        raise InputError("This model has no other decoder")

    old = dict(tree_flatten(vae.parameters()))
    new = READERS[family](mx.load(path))

    if any(key not in new or new[key].shape != value.shape for key, value in old.items()):
        raise InputError("This decoder was made for another model")

    vae.update(tree_unflatten([(key, new[key].astype(value.dtype)) for key, value in old.items()]))
