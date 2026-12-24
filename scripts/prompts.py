"""Draws several prompts in one process and looks for broken pictures.

Usage: prompts.py <engine folder> <model folder> <original model> [steps]

A picture must not be black, and the same prompt and seed must give the same picture again.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

LONG = "Close-up portrait photo of an old fisherman with a grey beard and a knitted sweater, pine forest behind"
PROMPTS = [
    LONG,
    "a photo of a woman",
    "a red bicycle on a wall",
    "a photo of a woman",
    LONG,
    "a cat",
    f"{LONG}. {LONG}",
]
SIDE = 512
# A picture of one colour packs to almost nothing.
EMPTY_BYTES = 20_000


def main(engine, model, base, steps="2"):
    engine = Path(engine).resolve()
    load = {"type": "load", "path": str(Path(model).resolve()), "base": base, "loras": [], "bits": None}
    seen, broken = {}, []

    with tempfile.TemporaryDirectory() as folder:
        jobs = [
            {
                "type": "generate",
                "id": str(number),
                "prompt": prompt,
                "width": SIDE,
                "height": SIDE,
                "seed": 1,
                "steps": int(steps),
                "enlarge": False,
                "images": [],
                "output": f"{folder}/{number}.png",
            }
            for number, prompt in enumerate(PROMPTS)
        ]
        lines = "".join(json.dumps(message) + "\n" for message in [load, *jobs])
        command = [engine / "python/bin/python3.12", "-I", "-B", engine / "worker.py", "mflux"]
        result = subprocess.run(command, input=lines, capture_output=True, text=True, check=True)
        errors = [line for line in result.stdout.splitlines() if '"error"' in line]

        if errors:
            raise SystemExit("\n".join(errors))

        for job in jobs:
            data = Path(job["output"]).read_bytes()
            digest = hashlib.sha256(pixels(data)).hexdigest()

            if len(data) < EMPTY_BYTES or seen.setdefault(job["prompt"], digest) != digest:
                broken.append(job["id"])

    print(f"{base}: {len(PROMPTS)} pictures, broken: {', '.join(broken) or 'none'}")
    raise SystemExit(1 if broken else 0)


def pixels(png):
    """The image data of a PNG without its other parts, which hold the time."""
    parts, at = [], 8

    while at < len(png):
        size = int.from_bytes(png[at : at + 4])

        if png[at + 4 : at + 8] == b"IDAT":
            parts.append(png[at + 8 : at + 8 + size])

        at += size + 12

    return zlib.decompress(b"".join(parts))


if __name__ == "__main__":
    main(*sys.argv[1:])
