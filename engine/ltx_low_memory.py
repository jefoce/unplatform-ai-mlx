"""LTX-2.5 on a Mac with little memory. The library reads the drawing part layer by layer when asked.

The part that reads the prompt is larger, and the library loads it whole. It runs once per prompt, so here
each of its layers is read when it is due and dropped right after.
"""

# Decoding in tiles uses no more than this.
DECODE_BUDGET_GB = "3"

FRAMES_AT_A_TIME = 4


def once(module):
    """Computes a layer before the next one starts, then gives its memory back. It cannot run again."""
    import mlx.core as mx
    from mlx.utils import tree_map

    kind = type(module)

    class Once(kind):
        def __call__(self, *args, **kwargs):
            result = kind.__call__(self, *args, **kwargs)
            mx.eval(result)
            empty = mx.zeros((1,))
            self.update(tree_map(lambda _weight: empty, self.parameters()), strict=False)

            return result

    module.__class__ = Once


def is_streamed(dit):
    from ltx_core_mlx.loader.block_streaming import StreamingLTXModel

    return isinstance(dit, StreamingLTXModel)


def keep_loras(dit, is_kept):
    """Takes LoRAs off a model that is read from the disk. It has them in a list, not attached to its layers."""
    if not is_streamed(dit):
        return

    sources = object.__getattribute__(dit, "_lora_sources")
    object.__setattr__(dit, "_lora_sources", [source for source in sources if is_kept(source._lora_path)])


def add_lora(dit, path, scale):
    """Puts a LoRA on a streamed model, beside its weights and not merged into them."""
    from ltx_core_mlx.loader import LTXV_LORA_BLOCK_PREFIX, LTXV_LORA_COMFY_RENAMING_MAP
    from ltx_core_mlx.loader.block_streaming import BlockLoraSource

    source = BlockLoraSource(
        path,
        block_prefix=LTXV_LORA_BLOCK_PREFIX,
        strength=scale,
        sd_ops=LTXV_LORA_COMFY_RENAMING_MAP,
        fuse=False,
    )
    sources = object.__getattribute__(dit, "_lora_sources")
    object.__setattr__(dit, "_lora_sources", [*sources, source])


def a_few_frames_at_a_time(encoder):
    """MLX needs many times the size of a clip to run one convolution over all of it. Slices give the same."""
    import mlx.core as mx
    import mlx.nn as nn

    class Sliced(nn.Conv3d):
        def __call__(self, clip):
            extra = self.weight.shape[1] - 1
            length = clip.shape[1] - extra

            # Only a convolution that neither pads nor skips frames can be cut like this.
            if self.stride[0] != 1 or self.padding[0] != 0 or length <= FRAMES_AT_A_TIME:
                parts = [super().__call__(clip)]
            else:
                parts = []

                for start in range(0, length, FRAMES_AT_A_TIME):
                    part = super().__call__(clip[:, start : min(start + FRAMES_AT_A_TIME, length) + extra])
                    mx.eval(part)
                    parts.append(part)

            result = mx.concatenate(parts, axis=1)
            mx.eval(result)

            return result

    for module in encoder.modules():
        if type(module) is nn.Conv3d:
            module.__class__ = Sliced


def read_prompt_in_layers():
    """The encoder is read from the file again for every prompt. Its weights load when a layer needs them."""
    from ltx_pipelines_mlx.utils.blocks import PromptEncoder

    if getattr(PromptEncoder, "in_layers", False):
        return

    load, encode = PromptEncoder.load, PromptEncoder.encode

    def load_in_layers(self):
        import mlx.core as mx

        if self._text_encoder is not None and self._feature_extractor is not None:
            return

        load(self)
        mx.set_cache_limit(512 * 1024**2)
        connector = self._feature_extractor.connector
        projection = connector.text_embedding_projection

        for layer in (
            self._text_encoder.tower.embed_tokens,
            *self._text_encoder.tower.layers,
            projection.video_aggregate_embed,
            projection.audio_aggregate_embed,
            *connector.video_embeddings_connector.transformer_1d_blocks,
            *connector.audio_embeddings_connector.transformer_1d_blocks,
        ):
            once(layer)

    def encode_in_layers(self, prompt):
        import mlx.core as mx

        result = encode(self, prompt)
        mx.eval(result)
        # The layers are empty now, so another prompt starts from the file.
        self.free()

        return result

    PromptEncoder.load = load_in_layers
    PromptEncoder.encode = encode_in_layers
    PromptEncoder.in_layers = True
