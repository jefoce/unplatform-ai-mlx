"""Krea 2 with more than one prompt per process."""


def pass_prompts():
    """Gives the prompt to every step as an input.

    mflux 0.25.0 compiles a new function per picture with the prompt inside it. MLX can find the
    compiled one of the picture before, and the result is black. Measured: 4 of 8 prompts in a row.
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

        compiled = mx.compile(predict)

        return lambda latents, timestep: compiled(latents, timestep, embeds, neg_embeds)

    Krea2._predict = staticmethod(predict_with)
