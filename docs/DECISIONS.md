# Decisions

## D1. Python libraries instead of a native engine

mflux, ltx-2-mlx and mlx-gen together cover the image models, LTX-2.5 and MiniMax-H3 on macOS 15. The native alternative we looked at in December 2026, mlx-serve, needs macOS 26 and covers few image models.

## D2. A repo and releases of its own

The archive has over 300 MB and changes rarely. Apart from the app, it is built only when it changes, and the app stays small for people who never use it. The app pins one version by hash.

## D3. One process per model, ended to stop

The libraries cannot stop cleanly at any moment. Ending the process always works, takes under a second, and is the only sure way to give memory back.

## D4. Three package folders

mflux and mlx-gen install a package with the same name, and ltx-2-mlx needs a newer MLX. Separate folders cost disk space and avoid a version that suits nobody.

## D5. No PyTorch

It would add several hundred MB. The models run without it, and leaving it out also closes the way for pickle files.

## D6. AGPL-3.0-only

The archive holds x264 and x265 under the GPL, through PyAV, so it needs a compatible license. This is the license of the app.

## D7. Two sizes for MiniMax-H3 at 480p only

Measured in December 2026 with one hard scene: drawing the first three of six steps small gave more natural faces and steadier objects at 832x480, together with a motion LoRA. At 1344x768 a blue glow showed around the person. The app decides when to use it.

## Layers come from the disk when memory is short

macOS would swap instead, which is slower and wears the disk by writing. Reading does not. mflux has a streamer for the steps of three models, and `low_memory.py` uses it for the steps and the text encoder of every image model we tried. LTX-2.5 has its own for the drawing part, and `ltx_low_memory.py` adds the part that reads the prompt.

Measured on 24 December 2026 with 4-bit files on an M4 Max, as macOS counts memory (`phys_footprint` at its peak), one run each. The prompt was one short sentence, without LoRAs or other add-ons. Krea 2 with its variety LoRA and the other picture decoder took 5.5 GB.

| Run                              | In memory | From the disk |
| -------------------------------- | --------- | ------------- |
| FLUX.2 klein 4B, 1024 x 1024     | 7.5 GB    | 2.5 GB        |
| Z-Image Turbo, 1024 x 1024       | 8.1 GB    | 2.4 GB        |
| Qwen-Image 2.1 Turbo, 1024 x 1024 | 16.4 GB  | 4.2 GB        |
| Krea 2 Turbo, 1024 x 1024        | 21.2 GB   | 4.5 GB        |
| FLUX.1 dev, 1024 x 1024          | 21.4 GB   | 2.9 GB        |
| Ideogram 4.6, 1024 x 1024        | 21.6 GB   | 4.0 GB        |
| LTX-2.5, 2 seconds at 480p       | 18.5 GB   | 5.0 GB        |

Longer LTX-2.5 clips vary: the same 5 seconds at 480p took 4.8, 5.3 and 6.8 GB. The app plans with the highest.

That Mac has 128 GB, so macOS kept the files in memory between the steps. On a small Mac every step reads them again, and a run takes longer than here. We have not measured how much.

A large part that cannot stream ends the run with a message, because the app has planned with the small number. That happens with a LoRA that changes the weights themselves, and with weights in another form than the model uses.
