"""Streaming decides by names and sizes in the files. MLX itself is not needed for that."""

import sys
import types
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parent.parent / "engine"

sys.path.insert(0, str(ENGINE))

import low_memory  # noqa: E402


class Layer:
    def __init__(self, weights):
        self.weights = weights

    def parameters(self):
        return self.weights


def weight(*shape):
    return types.SimpleNamespace(shape=shape)


@pytest.fixture
def files(tmp_path, monkeypatch):
    """A model folder. `stored` maps a file to its weights, as `mx.load` would return them."""
    stored = {}

    def add(name, weights):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        stored[str(path)] = weights

    core = types.SimpleNamespace(load=lambda path: stored[path])
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(
        sys.modules, "mlx.utils", types.SimpleNamespace(tree_flatten=lambda weights: list(weights.items()))
    )

    return tmp_path, add


def test_finds_layers_by_name_and_size(files):
    path, add = files
    add("transformer/0.safetensors", {"layers.0.norm.linear.weight": weight(4, 2)})

    place = low_memory.place_of("layers.", [Layer({"norm.linear.weight": weight(4, 2)})], path)

    assert place == (path / "transformer", "layers.")


def test_finds_layers_of_a_file_that_holds_more(files):
    path, add = files
    add("text_encoder/0.safetensors", {"language_model.layers.0.q.weight": weight(4, 2), "visual.q.weight": weight(1)})

    place = low_memory.place_of("layers.", [Layer({"q.weight": weight(4, 2)})], path)

    assert place == (path / "text_encoder", "language_model.layers.")


def test_leaves_a_lora_out_and_reads_the_layer_under_it(files):
    path, add = files
    add("transformer/0.safetensors", {"blocks.0.q.weight": weight(4, 2)})
    layer = Layer({"q.linear.weight": weight(4, 2), "q.lora_A": weight(9, 9)})

    assert low_memory.place_of("blocks.", [layer], path) == (path / "transformer", "blocks.")


def test_never_streams_weights_the_files_hold_in_another_precision(files):
    path, add = files
    add("transformer/0.safetensors", {"blocks.0.q.weight": weight(4, 16)})

    assert low_memory.place_of("blocks.", [Layer({"q.weight": weight(4, 2)})], path) is None


class Model:
    def __init__(self, *names):
        self.names = names
        self.callbacks = types.SimpleNamespace(register=lambda _stage: None)

        for name in names:
            setattr(self, name, name)


@pytest.mark.parametrize(
    ("part", "stops"), [("transformer", True), ("text_encoder", True), ("small_projection", False)]
)
def test_a_large_part_that_cannot_stream_ends_the_run(files, monkeypatch, part, stops):
    path, _add = files
    sys.modules["mlx.core"].disable_compile = lambda: None
    monkeypatch.setattr(low_memory, "parts_of", lambda model: model.names)
    monkeypatch.setattr(low_memory, "stream", lambda name, _path, cycle: name != part)
    monkeypatch.setattr(low_memory, "decode_in_strips", lambda _model: None)
    model = Model("vae", "transformer", "text_encoder", "small_projection")

    if stops:
        with pytest.raises(low_memory.InputError, match="cannot be read from the SSD"):
            low_memory.prepare(model, path)
    else:
        low_memory.prepare(model, path)
