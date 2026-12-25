"""What the app and the release job read from this repo."""

import re
from pathlib import Path

import pytest

import manifest

ROOT = Path(__file__).resolve().parent.parent
LOCKS = sorted((ROOT / "requirements").glob("*.txt"))
LOG = "# Changelog\n\n## 0.2.0 - 2027-01-02\n\nNew.\n\n## 0.1.0 - 2026-12-24\n\nOld.\n"


def packages(lock):
    return dict(re.findall(r"^([a-z0-9-]+)==([^ ]+)", lock.read_text(), re.MULTILINE))


def test_manifest_describes_the_archive(tmp_path):
    archive = tmp_path / manifest.archive_name()
    archive.write_bytes(b"engine")
    data = manifest.manifest(archive)

    assert data["archiveBytes"] == 6
    assert re.fullmatch(r"[0-9a-f]{64}", data["archiveSha256"])
    assert data["archiveUrl"].endswith(f"/v{manifest.version()}/{archive.name}")
    assert {"black-forest-labs/flux.2-klein-4b", "qwen/qwen-image-edit"} <= set(data["imageModels"])


def test_notes_hold_one_section_and_the_source_offer():
    text = manifest.notes(LOG, "0.2.0")

    assert text.startswith("New.")
    assert "Old." not in text
    assert "Source code offer" in text

    with pytest.raises(SystemExit):
        manifest.notes(LOG, "9.9.9")


def test_changelog_has_this_version():
    assert f"\n## {manifest.version()} - " in (ROOT / "CHANGELOG.md").read_text()


@pytest.mark.parametrize("lock", [item for item in LOCKS if "source" not in item.name], ids=lambda item: item.stem)
def test_every_package_is_locked_with_a_hash(lock):
    blocks = re.split(r"\n(?=\S)", lock.read_text().strip())

    assert len(packages(lock)) == len(blocks)
    assert all("--hash=sha256:" in block for block in blocks)
    assert "torch" not in packages(lock)


def test_source_packages_are_pinned_to_a_commit():
    lines = (ROOT / "requirements/ltx-2-mlx-source.txt").read_text().splitlines()
    pinned = [line for line in lines if not line.startswith("#")]

    assert len(pinned) == 2
    assert all(re.search(r"@[0-9a-f]{40}#", line) for line in pinned)
