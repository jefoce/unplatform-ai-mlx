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
