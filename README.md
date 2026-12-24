<h1>
  <img src="docs/images/header-light.svg#gh-light-mode-only" height="56" alt="Unplatform AI MLX">
  <img src="docs/images/header-dark.svg#gh-dark-mode-only" height="56" alt="Unplatform AI MLX">
</h1>

> Runs image and video models on your Mac for [Unplatform AI](https://github.com/jefoce/unplatform-ai). The app downloads this engine once in Settings, and then models run offline, with no cost per run.

You do not install anything from here by hand. Open **Settings** in the app, find **Apple Silicon (MLX)** and press **Download**.

## What you need

- A Mac with Apple Silicon and macOS 15 or newer.
- [Unplatform AI](https://github.com/jefoce/unplatform-ai/releases/latest).
- About 2 GB of free space for the engine. Models need more: from about 3 GB for a small image model to 45 GB and more for MiniMax-H3.

## Models

| Kind  | Models                                                                                              | Runs on           |
| ----- | --------------------------------------------------------------------------------------------------- | ----------------- |
| Image | FLUX.1, FLUX.2 klein, FLUX.3 klein, Qwen Image, Krea 2, Ideogram 4, Z-Image, FIBO, Anima and more   | mflux 0.25.0      |
| Video | LTX-2.5, with sound, start and end picture, audio track and references                              | ltx-2-mlx 0.19.0  |
| Video | MiniMax-H3, with sound, start picture and up to 12 references                                       | mlx-gen 0.41.1    |

The app finds and downloads the models. This engine holds none and never opens the network. Not every image model was run by us. The app marks those it does not know.

## How it works

The app starts one Python process per model and sends it one JSON message per line. The process answers the same way, with progress and the finished file. It opens no port, gets no key, and ends with the app. See [the protocol](docs/PROTOCOL.md).

## Updates

Each version of the app names the one engine version it works with. When a new app needs a newer engine, it downloads it at the next start. Your models stay.

## License

AGPL-3.0-only. See [LICENSE](LICENSE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the parts inside the archive. Models have their own licenses, which the app shows before a download.

## For developers

[DEVELOPMENT.md](docs/DEVELOPMENT.md) · [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [PROTOCOL.md](docs/PROTOCOL.md) · [SECURITY.md](docs/SECURITY.md) · [DECISIONS.md](docs/DECISIONS.md)
