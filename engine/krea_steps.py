"""Krea 2: several prompts per process, and LoRAs that work only in the first steps."""

from dataclasses import dataclass


@dataclass
class EarlyLora:
    """A LoRA that decides the composition and spoils the picture when it stays on for the detail."""

    scale: float
    min_sigma: float
    layers: list


def marked(files):
    """Scales that find their own layers again after mflux has mixed all LoRAs.

    Two LoRAs can have the same scale. A millionth on top tells them apart and changes nothing else.
    """
    return [
        file["scale"] * (1 + number * 1e-6) if file.get("minSigma") else file["scale"]
        for number, file in enumerate(files, start=1)
    ]


def early_loras(transformer, files, scales):
    """The layers of every file that has a lowest noise level."""
    from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear

    layers = [module for _, module in transformer.named_modules() if isinstance(module, LoRALinear)]

    early = [
        EarlyLora(scale, file["minSigma"], [layer for layer in layers if layer.scale == scale])
        for file, scale in zip(files, scales)
        if file.get("minSigma")
    ]

    # Left on for every step it would ruin the picture without a word.
    if any(not lora.layers for lora in early):
        raise RuntimeError("An early LoRA reached no layer")

    return early


def prepare(early=()):
    """Gives the prompt to every step as an input, and switches early LoRAs off in time.

    mflux 0.25.0 compiles a new function per picture with the prompt inside it. MLX can find the
    compiled one of the picture before, and the result is black. Measured: 4 of 8 prompts in a row.
    A compiled function also keeps the LoRA scales it first saw, so each set of scales has its own.
    """
    import mlx.core as mx
    from mflux.models.krea2.variants.txt2img.krea2 import Krea2

    def predict_with(transformer, embeds, neg_embeds, guidance):
        def predict(latents, timestep, embeds, neg_embeds):
            wanted = transformer(latents, timestep, embeds)

            if neg_embeds is None:
                return wanted

            unwanted = transformer(latents, timestep, neg_embeds)

            return unwanted + guidance * (wanted - unwanted)

        compiled = {}

        def step(latents, timestep):
            sigma = timestep.item() if early else 0
            active = tuple(sigma >= lora.min_sigma for lora in early)

            for lora, is_active in zip(early, active):
                for layer in lora.layers:
                    layer.scale = lora.scale if is_active else 0.0

            if active not in compiled:
                # Another function each time, or MLX finds the one with the other scales.
                compiled[active] = mx.compile(lambda *inputs: predict(*inputs))

            return compiled[active](latents, timestep, embeds, neg_embeds)

        return step

    Krea2._predict = staticmethod(predict_with)
