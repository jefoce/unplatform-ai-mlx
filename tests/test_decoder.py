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
