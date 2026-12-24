"""Lists the licenses inside a built engine folder.

Usage: notices.py <folder>          writes THIRD_PARTY_NOTICES.md
       notices.py <folder> --check  fails when that file is out of date
"""

import email
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "THIRD_PARTY_NOTICES.md"

# These packages leave the short license field empty, or put a whole text there. Read by hand.
KNOWN = {
    "cycler": "BSD-3-Clause",
    "hf_transfer": "Apache-2.0",
    "jinja2": "BSD-3-Clause",
    "kiwisolver": "BSD-3-Clause",
    "markdown-it-py": "MIT",
    "matplotlib": "PSF-2.0 style",
    "mdurl": "MIT",
    "safetensors": "Apache-2.0",
    "tokenizers": "Apache-2.0",
    "wcwidth": "MIT",
}

HEAD = """# Third-party notices

The engine archive holds these parts. Most Python packages keep their license text in their `*.dist-info` folder inside the archive. Written by `scripts/notices.py`.

## Parts under the GPL and LGPL

- **PyAV** (`av`) brings its own FFmpeg with x264 and x265, both under GPL-2.0-or-later. Sources: https://github.com/PyAV-Org/PyAV, https://github.com/PyAV-Org/pyav-ffmpeg, https://code.videolan.org/videolan/x264, https://bitbucket.org/multicoreware/x265_git
- **OpenCV** (`opencv-python`) brings FFmpeg under LGPL-2.1-or-later. Sources: https://github.com/opencv/opencv-python, https://ffmpeg.org

They are the reason the archive as a whole can only be passed on under GPL-compatible terms. This repo uses AGPL-3.0-only.

## Python runtime

CPython from https://github.com/astral-sh/python-build-standalone, PSF-2.0. The licenses of the libraries inside it are listed there.

## Python packages

| Package | Version | License |
| --- | --- | --- |
"""


def license_of(info):
    name = info["Name"].lower()

    if name in KNOWN:
        return KNOWN[name]

    text = info["License-Expression"] or (info["License"] or "").strip()

    if text.startswith("MIT License"):
        return "MIT"

    if not text or "\n" in text or len(text) > 60:
        raise SystemExit(f"{info['Name']}: read its license and add it to KNOWN")

    return text


def notices(folder):
    rows = set()

    for path in Path(folder).glob("site-*/*.dist-info/METADATA"):
        info = email.message_from_string(path.read_text(encoding="utf-8"))
        rows.add((info["Name"].lower(), info["Version"], license_of(info)))

    if not rows:
        raise SystemExit(f"{folder} holds no packages")

    return HEAD + "".join(f"| {name} | {version} | {text} |\n" for name, version, text in sorted(rows))


def main(folder, *options):
    text = notices(folder)

    if "--check" not in options:
        TARGET.write_text(text)
    elif TARGET.read_text() != text:
        raise SystemExit("THIRD_PARTY_NOTICES.md is out of date. Run scripts/notices.py.")


if __name__ == "__main__":
    main(*sys.argv[1:])
