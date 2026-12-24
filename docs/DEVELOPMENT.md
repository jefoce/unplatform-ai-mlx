# Development

## Setup

You need a Mac with Apple Silicon, macOS 15 or newer, and [uv](https://docs.astral.sh/uv/). `shellcheck` and `actionlint` come from Homebrew.

```bash
uv sync
uv run pytest
```

The tests need no model, no MLX and no Mac.

## Build the engine

```bash
bash scripts/build.sh build/engine
bash scripts/pack.sh build/engine
bash scripts/smoke.sh dist/unplatform-ai-mlx-*.tar.gz
```

`build.sh` downloads a pinned Python and all packages. It takes a few minutes the first time. After a change in `engine/` only, `pack.sh` is enough.

`dist/` then holds:

| File                                               | For                                          |
| -------------------------------------------------- | -------------------------------------------- |
| `unplatform-ai-mlx-<version>-macos-arm64.tar.gz` | The app downloads and unpacks it                 |
| `engine-release.json`                              | Version, link, size, hash and image models   |
| `SHA256SUMS.txt`                                   | Hashes for people                            |

## Try it in the app before a release

1. Copy the archive to `mlx-bundle.tar.gz` in the storage folder of the app.
2. Copy `engine-release.json` to `src/core/mlx/engine-release.json` in the app, and set `archiveUrl` to `null` there. The app then uses the local archive.
3. Restart the app. It replaces an older engine by itself.

## Check an image model

```bash
python3 scripts/prompts.py build/engine <folder of the model> krea/krea-2-turbo
```

It draws seven prompts in one process and fails when a picture is empty or the same prompt gives another picture. Run it for every image model you have after an update of mflux.

## Drive the worker by hand

```bash
build/engine/python/bin/python3.12 -I -B build/engine/worker.py mflux
```

Then type one JSON message per line, as in [PROTOCOL.md](PROTOCOL.md).

## Update a package

1. Change the version in the lock file in `requirements/`, with the packages it needs. Lock again for macOS 15, for example for mflux:

   ```bash
   sed -nE 's/^([a-z0-9-]+==[^ ]+).*/\1/p' requirements/mflux.txt > build/mflux.in
   MACOSX_DEPLOYMENT_TARGET=15.0 uv pip compile build/mflux.in --no-deps --generate-hashes \
     --only-binary :all: --python-version 3.12 --python-platform aarch64-apple-darwin \
     --no-header --no-annotate -o requirements/mflux.txt
   ```

2. Build into a new folder, then run `python3 scripts/notices.py build/engine`. It stops at a license it cannot read.
3. Run a real model of that runtime and compare it with the result before the update.

`--no-deps` is on purpose: the lock files are complete, and PyTorch stays out although mflux lists it.

## Release

1. On the version branch, replace `unreleased` with the date in `CHANGELOG.md`.
2. Open a pull request into `releases`, titled `X.Y.Z`. The checks build, pack and smoke test the engine.
3. Squash merge it with the same title. The release workflow builds the archive, tags `vX.Y.Z` and publishes the release.
4. In the app, replace `src/core/mlx/engine-release.json` with the file from the release, and run the tests there. They fail when the app offers a model this engine does not know.
