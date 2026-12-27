# Changelog

## 0.2.0 - 2026-12-27

### Added

- **LoRAs for Ideogram 4.6**, in the format of diffusers, ComfyUI and kohya.
- **Videos as references for LTX-2.5.** LTX-Ripple carries a changed first frame through a video and keeps its sound. Union Control makes a clip that follows a depth, pose or edge video.

### Fixed

- A WAV file at 48 kHz in stereo failed as the audio track of an LTX-2.5 clip, after the whole clip was drawn.

## 0.1.0 - 2026-12-24

The first engine: image and video models on Macs with Apple Silicon, for Unplatform AI.

### Added

- **Images** through mflux 0.25.0: FLUX.1, FLUX.2 klein, FLUX.3 klein, Qwen Image and Qwen Image Edit, Krea 2, Ideogram 4, Z-Image, FIBO and more. Text to image, edits with references, LoRAs from Hugging Face and Civitai, and sizes up to 4K.
- **LTX-2.5** through ltx-2-mlx 0.19.0: video with sound from text, a start and an end picture or an audio track, with references, a detail pass and two picture decoders.
- **MiniMax-H3** through mlx-gen 0.41.1: video with sound from text or a start picture, and from up to 12 reference pictures, videos and sounds.
- **Cleaner skin and fabric** for Krea 2 and Qwen-Image 2.1 with the Texture-Fix decoder, as an add-on.
- **More variety** for Krea 2 with the SDA LoRA, which the engine switches off after the first steps.
- **Two sizes** for MiniMax-H3 with references: the first steps are drawn small, the rest at full size.
- **Macs with 8 or 16 GB.** When a model does not fit in memory, the engine reads its layers from the disk while it runs. Tried with ten image models, LTX-2.5 and MiniMax-H3 (without references).
- **One archive** with its own Python. It needs macOS 15 or newer and installs nothing on the system.
