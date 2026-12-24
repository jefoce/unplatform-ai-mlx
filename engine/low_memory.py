"""Runs an image model on a Mac with little memory: one layer at a time, read from the disk when it is due.

A part of the model then takes the room of two of its layers. Reading wears nothing. The swap that macOS
would use instead writes, and is much slower. The streamer is the one of mflux, which it offers for the
steps of three models. Here it runs every model, and the text encoder too, which is often the larger part.
"""

import gc
from pathlib import Path

from inputs import InputError

# Freed memory MLX keeps for the next layer. Enough for a few layers, and little beside them.
CACHE_LIMIT_BYTES = 512 * 1024**2

# A shorter list is no stack of layers, but a few small steps in a row.
LAYERS_MIN = 5

# Other names under which a model calls a layer. Only Qwen-Image 2.1 has them: it reads the prompt once, then
# only draws, and edits keep what they read of a reference.
ENTRY_POINTS = ("text_forward", "image_forward", "forward_reference")


class NothingLoaded:
    """Some models read all of their weights while they are built. Here every weight waits for its layer."""

    def __enter__(self):
        import mlx.core as mx

        self.eval = mx.eval
        mx.eval = lambda *_args, **_kwargs: None

    def __exit__(self, *_error):
        import mlx.core as mx

        mx.eval = self.eval


def cannot_stream(what, way_out):
    return (
        f"{what} cannot be read from the SSD while it runs, and there is too little memory for all of it. "
        f"Close other apps, raise the memory limit in Settings > Engine, or {way_out}."
    )


def prepare(model, path):
    """The app counts on a small run, so a large part that cannot stream ends it before the first step."""
    import mlx.core as mx

    # A compiled part runs as one piece, so its layers could not come one by one.
    mx.disable_compile()
    for name in parts_of(model):
        part = getattr(model, name)

        if "vae" in name:
            continue

        is_encoder = "encoder" in name
        is_large = is_encoder or "transformer" in name

        if not stream(part, Path(path), cycle=not is_encoder) and is_large:
            raise InputError(cannot_stream("This model", "choose a smaller version"))

    decode_in_strips(model)
    model.callbacks.register(Stages(model))


def parts_of(model):
    import mlx.nn as nn

    return [
        name
        for name, part in {**vars(model), **dict(getattr(model, "items", dict)())}.items()
        if isinstance(part, nn.Module)
    ]


def stacks_of(module, prefix=""):
    """Every stack of layers inside a part, with the name of its weights."""
    import mlx.nn as nn

    for name, child in module.children().items():
        if isinstance(child, nn.Module):
            yield from stacks_of(child, f"{prefix}{name}.")
        elif (
            isinstance(child, list) and len(child) >= LAYERS_MIN and all(type(item) is type(child[0]) for item in child)
        ):
            yield f"{prefix}{name}.", getattr(module, name)


def stream(part, path, cycle):
    """False when the files hold these weights in another form, such as a precision that is reduced on loading."""
    from mflux.models.common.ssd_stream.streamer import Streamer

    found = [(layers, *place) for prefix, layers in stacks_of(part) if (place := place_of(prefix, layers, path))]

    if not found or len(found) < len(list(stacks_of(part))):
        return False

    # Both would keep a second copy of every layer.
    for name in ("compile_steps", "use_packed_projections"):
        if hasattr(part, name):
            setattr(part, name, False)

    streamer = Streamer(cycle=cycle)

    for layers, folder, prefix in found:
        streamer.wrap(layers, folder, prefix, methods=ENTRY_POINTS)

    return True


def place_of(prefix, layers, path):
    """Folder and name in the files of a stack of layers. A file can hold more, and then its names are longer."""
    from mlx.utils import tree_flatten

    weights = {name: value.shape for name, value in tree_flatten(layers[0].parameters()) if "lora" not in name.lower()}
    first = f"{prefix}0."

    for folder in sorted({file.parent for file in path.rglob("*.safetensors")}):
        shapes = shapes_in(folder)

        for start in sorted({key.split(first)[0] for key in shapes if first in key}, key=len):
            if all(
                shape in (shapes.get(start + first + name), shapes.get(start + first + plain(name)))
                for name, shape in weights.items()
            ):
                return folder, start + prefix

    return None


def shapes_in(folder):
    """Reads only the headers."""
    import mlx.core as mx

    return {name: value.shape for file in folder.glob("*.safetensors") for name, value in mx.load(str(file)).items()}


def plain(name):
    """A LoRA wraps a layer and moves its weights one level down."""
    return name.replace(".linear.", ".").replace(".base_linear.", ".")


def decode_in_strips(model):
    """Pictures are large inside a decoder. In strips it needs little, and each way here keeps the colours."""
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder
    from mflux.models.common.vae.tiling_config import TilingConfig
    from mflux.models.flux.model.flux_vae.vae import VAE as flux_vae  # noqa: N811
    from mflux.models.qwen21.model.qwen21_vae.vae import Decoder as Qwen21Decoder
    from mflux.models.z_image.model.z_image_vae.vae import VAE as z_image_vae  # noqa: N811

    if type(model.vae) is flux_vae:
        # Both read the same decoder, but only the class for Z-Image can work in strips.
        for part in (model.vae.decoder.conv_in, model.vae.decoder.conv_out):
            part.conv = part.conv2d

        for block in model.vae.decoder.up_blocks:
            if "upsamplers" not in block:
                block.upsamplers = None

        model.vae.__class__ = z_image_vae

    if hasattr(model.vae, "decode_mode"):
        model.vae.decode_mode = VAEBlockDecoder.LOW_MEMORY
    elif hasattr(model, "tiling_config"):
        model.tiling_config = TilingConfig()

    if hasattr(model.vae, "encoder"):
        step_by_step(model.vae.encoder)

    # The strips overlap enough for the same pixels, whatever their height.
    Qwen21Decoder.LOW_ROWS = 8
    Qwen21Decoder.STRIP_BUDGET = 4096


def step_by_step(part):
    """Computes a part operation by operation. Whole, it holds a picture of every layer at once."""
    import mlx.core as mx
    import mlx.nn as nn

    kinds = {}
    heavy = (nn.Conv2d, nn.Conv3d, nn.GroupNorm)

    def stepped(kind):
        class StepByStep(kind):
            def __call__(self, *args, **kwargs):
                result = kind.__call__(self, *args, **kwargs)
                mx.eval(result)

                return result

        return StepByStep

    for module in part.modules():
        if isinstance(module, heavy):
            kind = type(module)
            kinds.setdefault(kind, stepped(kind))
            module.__class__ = kinds[kind]


class Stages:
    """Frees a part of the model as soon as it is done. mflux calls this around the steps."""

    def __init__(self, model):
        self.model = model

    def free(self, word):
        import mlx.core as mx

        for name in parts_of(self.model):
            if word in name and "vae" not in name:
                setattr(self.model, name, None)

        gc.collect()
        mx.clear_cache()

    def call_before_loop(self, *_args, **_kwargs):
        self.free("encoder")

    def call_after_loop(self, *_args, latents=None, **_kwargs):
        import mlx.core as mx

        if latents is not None:
            mx.eval(latents)

        self.free("transformer")
