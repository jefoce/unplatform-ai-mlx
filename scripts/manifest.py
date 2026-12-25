"""Describes a packed engine for the app.

Usage: manifest.py version | name | notes | write <dist folder>
"""

import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPOSITORY = "https://github.com/jefoce/unplatform-ai-mlx"
MANIFEST = "engine-release.json"

SOURCE_OFFER = (
    "Source code offer: the archive bundles PyAV and OpenCV, which carry FFmpeg, and PyAV also x264 and x265 "
    "under the GPL. Versions and source links are in THIRD_PARTY_NOTICES.md. We offer the corresponding source "
    f"by download for three years after this release. Request it at {REPOSITORY}/issues."
)


def version():
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def archive_name():
    return f"unplatform-ai-mlx-{version()}-macos-arm64.tar.gz"


def image_models():
    """Models the mflux runner knows. The app offers exactly these."""
    sys.path.insert(0, str(ROOT / "engine"))
    from runner_mflux import EDIT_ONLY, MODELS

    return sorted({*MODELS, *EDIT_ONLY})


def notes(changelog, wanted):
    """The section of one version, and the offer the GPL parts need."""
    found = re.search(rf"^## {re.escape(wanted)} - .*?\n(.*?)(?=^## |\Z)", changelog, re.MULTILINE | re.DOTALL)

    if not found:
        raise SystemExit(f"CHANGELOG.md has no '## {wanted} - ...' section")

    return f"{found.group(1).strip()}\n\n{SOURCE_OFFER}\n"


def manifest(archive):
    with archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()

    return {
        "version": version(),
        "archiveUrl": f"{REPOSITORY}/releases/download/v{version()}/{archive.name}",
        "archiveBytes": archive.stat().st_size,
        "archiveSha256": digest,
        "imageModels": image_models(),
    }


def main(command, *rest):
    if command == "version":
        print(version())
    elif command == "name":
        print(archive_name())
    elif command == "notes":
        print(notes((ROOT / "CHANGELOG.md").read_text(), version()), end="")
    elif command == "write":
        dist = Path(rest[0])
        text = json.dumps(manifest(dist / archive_name()), indent=2)
        (dist / MANIFEST).write_text(text + "\n")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*(sys.argv[1:] or [""]))
