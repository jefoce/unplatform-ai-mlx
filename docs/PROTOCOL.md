# Protocol

One JSON message per line, UTF-8. The app writes to stdin and reads stdout. Log text goes to stderr and has no fixed form.

Start: `worker.py mflux | ltx-2-mlx | mlx-gen`

The app sets `TMPDIR` to a folder it empties, because a run that is stopped cannot clean up.

`worker.py <runtime> check` loads every library, answers `checked` and ends. It loads no model. The app runs it before a new engine replaces the old one.

There is no version in the messages. The app pins one engine version, and both change together.

## From the app

### `load`

| Field     | Type                    | Meaning                                                                |
| --------- | ----------------------- | ---------------------------------------------------------------------- |
| `path`    | string                  | Folder of the model files                                              |
| `base`    | string                  | Original model, such as `black-forest-labs/FLUX.2-klein-4B`            |
| `bits`    | number or null          | Reduce precision while loading                                         |
| `stream`  | boolean                 | Read each layer from disk when it is due. Not for MiniMax-H3 with references |
| `loras`   | list                    | See below, in the order they are applied                               |
| `workDir` | string                  | Folder for renamed copies of LoRAs                                     |

A LoRA has `path`, `scale`, `isFirstPass` (video: leave it out of the refine pass), `isRenoised` (add fresh noise after every step), `minSigma` (Krea 2: use it only while the noise level is at least this, or null) and `role`:

| `role`             | Used by    | Meaning                                                        |
| ------------------ | ---------- | -------------------------------------------------------------- |
| null               | all        | A plain LoRA                                                   |
| `slots`            | LTX-2.5    | One slot per reference                                         |
| `sheet`            | LTX-2.5    | All references on one sheet                                    |
| `edit`             | LTX-2.5    | One video and its changed first frame. The clip is as long as the video, and keeps its sound. Sound that cannot be read ends the run |
| `control`          | LTX-2.5    | One depth, pose or edge video, and a start picture if there is one |
| `detail`           | LTX-2.5    | One more pass over the finished clip                           |
| `reference-model`  | MiniMax-H3 | Not a LoRA: the transformer made for references                |
| `reference-speed`  | MiniMax-H3 | Fewer steps with references                                    |
| `reference-motion` | MiniMax-H3 | Steadier movement, only together with `draft`                  |
| `decoder`          | Images     | Not a LoRA: another picture decoder for Krea 2 and Qwen-Image 2.1 |

### `generate`

| Field            | Type            | Meaning                                                                  |
| ---------------- | --------------- | ------------------------------------------------------------------------ |
| `id`             | string          | Comes back in every answer                                               |
| `prompt`         | string          |                                                                          |
| `negativePrompt` | string or null  |                                                                          |
| `width`, `height` | number         | Already aligned to what the model takes                                  |
| `seed`           | number          |                                                                          |
| `steps`          | number          |                                                                          |
| `sigmas`         | list or null    | Noise levels to use instead of the model's own, down to 0                |
| `draft`          | object or null  | MiniMax-H3 with references: `width`, `height` and `steps` of the small part |
| `guidance`       | number or null  |                                                                          |
| `scheduler`      | string or null  |                                                                          |
| `stepCache`      | number or null  | Share of steps that reuse the step before                                |
| `decoder`        | string or null  | LTX-2.5: `best` or `fast`                                                |
| `enlarge`        | boolean         | Images: draw at half size, then redraw detail in tiles                   |
| `seconds`        | number or null  | Length of a video                                                        |
| `images`         | list of strings | Pictures to edit, or the start picture of a video                        |
| `endImage`       | string or null  | LTX-2.5                                                                  |
| `audio`          | string or null  | LTX-2.5: the track the clip follows                                      |
| `references`     | list            | Video: `kind` (`image`, `video`, `audio`) and `path`, in the user's order |
| `output`         | string          | File to write                                                            |

Null means the runner leaves it to the library.

## From the worker

| Message    | Fields                       | When                                                             |
| ---------- | ---------------------------- | ---------------------------------------------------------------- |
| `ready`    |                              | The runtime is loaded                                            |
| `loaded`   |                              | The model is loaded                                              |
| `progress` | `id`, `step`, `total`        | `step` counts from 1. The last one is the saving                 |
| `done`     | `id`, `peakBytes`            | The file is written                                              |
| `error`    | `id` (null for `load`), `message` | The process goes on and takes the next message              |

An error the user can fix starts with `Input: `. Any other one starts with the name of the Python error.

## Stop

There is no message for it. The app ends the process.
