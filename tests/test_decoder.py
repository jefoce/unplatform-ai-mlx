"""Choosing a picture decoder needs no MLX. Loading one was checked with real models."""

import pytest

import picture_decoder
import runner_mflux


@pytest.fixture
def engine(monkeypatch):
    engine = runner_mflux.Engine(lambda *_args, **_fields: None)
    monkeypatch.setattr(engine, "prepare", lambda _is_edit: None)

    return engine


def load(engine, *files):
    engine.load({"path": "model", "base": "krea/krea-2-turbo", "loras": list(files)})


def test_takes_the_decoder_out_of_the_loras(engine):
    style = {"path": "style.safetensors", "scale": 1, "role": None}
    load(engine, {"path": "vae.safetensors", "scale": 1, "role": "decoder"}, style)

    assert engine.decoder == "vae.safetensors"
    assert engine.loras == [style]


def test_goes_back_to_the_decoder_of_the_model(engine):
    load(engine, {"path": "vae.safetensors", "scale": 1, "role": "decoder"})
    load(engine)

    assert engine.decoder is None


def test_leaves_other_models_as_they_are():
    model = object()
    picture_decoder.prepare(model, "flux", None)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("conv2.weight", "post_quant_conv.weight"),
        ("decoder.head.0.gamma", "decoder.norm_out.gamma"),
        ("decoder.middle.2.residual.6.bias", "decoder.mid_block.resnets.1.conv2.bias"),
        ("decoder.upsamples.1.upsamples.3.time_conv.bias", "decoder.up_blocks.1.upsampler.time_conv.bias"),
        ("decoder.upsamples.2.upsamples.0.shortcut.bias", "decoder.up_blocks.2.resnets.0.conv_shortcut.bias"),
        ("decoder.upsamples.4.upsamples.1.residual.2.weight", "decoder.up_blocks.4.resnets.1.conv1.weight"),
    ],
)
def test_reads_the_names_of_the_small_file(name, expected):
    assert picture_decoder.qwen_name(name) == expected
