# AGENTS.md

Rules for coding agents working in this repo. Setup and how-tos are in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). Architecture is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Before saying done

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest && shellcheck scripts/*.sh .github/scripts/*.sh
```

- When `requirements/`, `.python-version` or `scripts/` change: also build, pack and smoke test the archive. The commands are in DEVELOPMENT.md.
- When a runner in `engine/` changes: also run one real model of that runtime, with several prompts of different length in one process. Tests never load a model, so they cannot show a broken picture.
- Look at the result. Check faces, hands, edges and movement at full size, not only that a file exists.
- Report what was verified and what was not. Measured numbers say "measured", with the Mac, memory, model, size and steps. Guesses say "estimate".

## Git

- Flow: version branch `X.Y.Z` (no `v`), pull request into `releases`, squash merge. The tag `vX.Y.Z` and the release come from the workflow, never by hand.
- `releases` is the default branch. Never commit to it.
- Work on the branch named after the next version. Create it locally if it does not exist.
- The first commit on a new branch bumps `version` in `pyproject.toml`, runs `uv lock`, and opens `## X.Y.Z - unreleased` in `CHANGELOG.md`. Replace `unreleased` with the date in the last commit before the PR.
- Commit message: `TYPE: X.Y.Z Message`, where X.Y.Z is the version of the current branch. Optional description after a blank line. No task ids or review ids.
- Message completes "If applied, this commit will ...", imperative mood, no trailing period.
- Types: CRITICAL (critical fix), FIX (bug fix), HACKFIX (workaround until a proper fix), FEAT (user-facing feature added or removed), CODE (internal feature invisible to users), PERF (performance), SECURITY (security improvement), DOCS (documentation), STYLE (formatting only), REFACTOR (no behavior change), TEST (tests), CHORE (tiny fixes, config, deps), BUILD (build scripts and artifacts), CI (workflows and checks), TEXT (user-facing text only).
- Examples: `FEAT: 0.2.0 Add an end picture to MiniMax-H3`, `BUILD: 0.2.0 Update mflux to 0.26.0`.
- One commit per item. Bulk tool runs get their own commit, usually STYLE.
- The pull request and its squash commit are titled `X.Y.Z`. The release workflow depends on it.
- Before 1.0: patch for fixes only, minor for features, new models or any change of a message. Propose the bump in the report.
- Never push, force push, tag, create releases, open pull requests or change remotes unless the user asks for that exact action in the current message.
- Before saying done: `git status` is clean, and the report lists the branch and commit hashes.

## Changelog

- Compare the section with the previous release, not with earlier builds of this version.
- One bullet per change a user can notice. Short sentences, no internal names.
- Tests, CI and refactors are not listed.

## Hard rules

- The engine never opens the network and never downloads. A missing file is an error.
- It writes only to the output path and the work folder the app names.
- Stdout is for messages. Libraries print, so the worker sends their output to stderr.
- One process holds one runtime and one model. Ending the process is how a run is stopped and memory is freed. Never add a cancel message.
- Packages of two runtimes never meet in one process: mflux and mlx-gen both install a package named `mflux`.
- Never add PyTorch, and never load pickle files (`.pt`, `.ckpt`, `.bin`). Only safetensors.
- Never edit an installed package. Change its behavior from our code, in one named function, with a comment that says why.
- Every message field the app can send is in [docs/PROTOCOL.md](docs/PROTOCOL.md). A change there needs a new engine version and a matching change in the app.
- Every package is locked with a hash in `requirements/`. A git package is locked to a commit.
- A new package goes through `scripts/notices.py`. Stop and ask before adding one that is not GPL-compatible.
- Numbers from an author (steps, noise levels, scales, limits) keep a comment with their source.
- No model files, results or personal paths in the repo.

## Python

- Python 3.12, the version in `.python-version`.
- `import mlx`, `mflux` and other heavy packages inside functions, not at the top of a file, unless the file runs only in one runtime. Tests import the rest without them.
- Up to 2 arguments positional. 3 or more: keyword-only after `*`.
- Boolean names start with `is_`, `has_`, `can_`, `should_` or `did_`.
- What the user can fix raises `InputError` with a sentence for them. Anything else goes up as it is.
- Release what you do not need before a large step: `mx.clear_cache()`, or drop the model. Finish work in pieces with `mx.eval` when the library would plan it all at once.
- Files stay near 300 lines. Split by job, never by squeezed formatting.

## Style

- Terse. Short sentences. No hype, no filler, no em dashes in prose or comments.
- Comments explain why, not what.
- Early returns over nested branches.
- Formatting is Ruff's. Never work around it.
- Smallest diff that solves the problem. No drive-by refactors.

## Quick map

- Messages and process: `engine/worker.py`
- Images: `engine/runner_mflux.py`, `engine/lora_names.py`, `engine/ideogram_loras.py`, `engine/picture_decoder.py`, `engine/krea_steps.py`
- LTX-2.5: `engine/runner_ltx.py`, `engine/ltx_references.py`, `engine/ltx_guides.py`, `engine/ltx_detail.py`
- MiniMax-H3: `engine/runner_h3.py`, `engine/h3_*.py`
- Packages: `requirements/`
- Build, pack, smoke test, notices, manifest: `scripts/`
- Workflows: `.github/workflows`, with their scripts in `.github/scripts`
