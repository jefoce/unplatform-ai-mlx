# Architecture

## 1. Overview

```
Unplatform AI (Node server)
        |  stdin and stdout, one JSON message per line
   worker.py <runtime>
        |
   runner_mflux.py | runner_ltx.py | runner_h3.py
        |                |                |
   site-mflux       site-ltx         site-mlxgen
```

The app owns everything around a run: model downloads, the queue, memory checks, settings and files. The engine gets full paths and final numbers, and makes one file.

## 2. Code map

| Path                   | Contents                                                                                     |
| ---------------------- | -------------------------------------------------------------------------------------------- |
| `engine/worker.py`     | Process, messages, errors, and the watch that ends it with the app                           |
| `engine/inputs.py`     | `InputError`, the error a user can fix, and cropping a picture to a clip                     |
| `engine/runner_mflux.py` | All image models: loading, LoRAs, references, noise levels, and enlarging in tiles         |
| `engine/lora_names.py` | Renames LoRA tensors to what mflux knows                                                     |
| `engine/ideogram_loras.py` | Loads LoRAs for Ideogram 4.6, which mflux cannot                                         |
| `engine/krea_steps.py` | Keeps Krea 2 from drawing black pictures after a change of prompt, and ends early LoRAs    |
| `engine/picture_decoder.py` | Swaps the picture decoder, and decodes Krea 2 in tiles to save memory                  |
| `engine/runner_ltx.py` | LTX-2.5: start and end picture, audio track, LoRAs for the first pass, the choice of decoder |
| `engine/ltx_references.py`, `ltx_detail.py` | Reference pictures and voices, and the detail pass                      |
| `engine/ltx_guides.py` | A video that guides the clip: a changed first frame, or a depth, pose or edge video         |
| `engine/runner_h3.py`  | MiniMax-H3 from text or a start picture, and the entry for references                        |
| `engine/h3_references.py` | Reads reference pictures, videos and sounds, and checks their limits                      |
| `engine/h3_ref_weights.py`, `h3_ref_model.py` | The transformer made for references, and its pipeline                 |
| `engine/h3_two_sizes.py` | First steps small, the rest at full size                                                   |
| `engine/low_memory.py`     | Image models with layers from the disk                                                  |
| `engine/ltx_low_memory.py` | The same for LTX-2.5                                                                    |
| `requirements/`        | One lock file per runtime                                                                    |
| `scripts/`             | Build, pack, manifest, notices and smoke test                                                |

## 3. The archive

```
python/        Python 3.12
site-mflux/    packages of one runtime
site-ltx/
site-mlxgen/
worker.py and the other files of engine/, side by side
```

The app unpacks it to `engines/mlx/<version>/` and starts `python/bin/python3.12 -I -B worker.py <runtime>`. The archive holds no links. Python finds its packages next to `worker.py`, so the folder can be anywhere.

## 4. Life of a process

1. The app starts it for one runtime. The worker answers `ready`.
2. `load` brings one model with its LoRAs. The worker answers `loaded`.
3. Each `generate` makes one file, with `progress` on the way and `done` or `error` at the end. The model stays loaded.
4. The app ends the process to stop a run, to load something else, or after some idle minutes. macOS then has the memory back at once.

A crash of the app closes stdin and changes the parent process. The worker sees either one and ends.

## 5. Memory

MLX plans work first and computes later, so a careless step holds everything at once. Three rules came from measured peaks:

- The cache for freed memory has a limit.
- The MiniMax-H3 transformer is dropped before the decoder runs, and before reference videos are read.
- The picture encoder and decoder of MiniMax-H3 finish each tile before the next one. Measured on an M4 Max with 128 GB, a 5 second clip at 832x480 in two sizes: 36 GB, from 42 GB, with identical frames.
- Krea 2 decodes in tiles. Measured at 1024x1024: 24 GB, from 31 GB. FLUX.1 and MOSS-Image would show the tiles, so they decode the whole picture.
