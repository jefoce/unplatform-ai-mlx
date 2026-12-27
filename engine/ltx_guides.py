"""A video that guides an LTX-2.5 clip. Each way needs an add-on LoRA made for it.

"edit": LTX-Ripple. The first frame of a video, changed by the user, and the video itself. The change
    goes through the whole clip. Follows the workflow at huggingface.co/WepeNerd/LTX-Ripple.
"control": IC-LoRA-Union-Control. A depth, pose or edge video. The clip takes its movement and layout.

Both draw the clip in one pass at the full size: Ripple was made so, and the guide of Union Control has half
the size of the clip, which fits the grid of the model only there.
"""

import os
import re
import subprocess
from dataclasses import dataclass

from inputs import InputError

FRAME_RATE = 24
MODES = ("edit", "control")

# A clip may go on this long after its guide ends. The last picture is held for it.
SPARE_FRAMES = 12

# From the workflow of the author. The user's words then only describe the change.
EDIT_PROMPT = (
    "Use the reference video for motion, timing, camera movement, composition, and unchanged scene content, "
    "while consistently propagating the visual edit established in the first frame throughout the video."
)


@dataclass
class Guide:
    mode: str
    path: str
    video: str
    picture: str | None = None
    frames: object = None
    scale: int = 1


def guide_of(add_on, files):
    """The one video of a run, and the picture next to it."""

    def paths(kind):
        return [file["path"] for file in files if file["kind"] == kind]

    pictures, videos = paths("image"), paths("video")

    if paths("audio"):
        raise InputError("This add-on takes no reference sounds")

    if len(videos) != 1 or len(pictures) > 1:
        raise InputError("This add-on takes one reference video and one picture")

    if add_on["role"] == "edit" and not pictures:
        raise InputError("This add-on needs the video and its first frame with your change, as a picture")

    return Guide(add_on["role"], add_on["path"], videos[0], next(iter(pictures), None))


def run_ffmpeg(arguments):
    return subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *arguments], capture_output=True, timeout=600)


def frames_of(path, *, count, width, height):
    """Up to `count` frames at the rate of the clip, filling its shape: (frames, height, width, 3)."""
    import numpy as np

    fill = f"fps={FRAME_RATE},scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
    raw = ["-frames:v", str(count), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    result = run_ffmpeg(["-i", str(path), "-map", "0:v:0", "-vf", fill, *raw])
    size = width * height * 3
    found = len(result.stdout) // size

    if result.returncode != 0 or found == 0:
        raise InputError("The reference video could not be read. Try an MP4 file.")

    return np.frombuffer(result.stdout[: found * size], dtype=np.uint8).reshape(found, height, width, 3)


def held(frames, count):
    """Holds the last picture for a moment. A clip much longer than its guide would lose it half way."""
    import numpy as np

    missing = count - len(frames)

    if missing > SPARE_FRAMES:
        seconds = int(len(frames) / FRAME_RATE)

        raise InputError(f"The reference video ends after {seconds} seconds. Choose a clip that is not longer.")

    return np.concatenate([frames[:count], np.repeat(frames[-1:], max(missing, 0), axis=0)])


def length_of(found, count):
    """An edit is as long as its video, on the grid of the model: groups of eight frames plus one."""
    return min(count, max(1, round((found - 1) / 8)) * 8 + 1)


def edited(frames, picture):
    """The changed picture stands before the video, as in the workflow, and the last frame makes room."""
    import numpy as np
    from PIL import Image, ImageOps

    from ltx_references import flat, open_upright

    _, height, width, _ = frames.shape
    first = ImageOps.fit(flat(open_upright(picture), "white"), (width, height), Image.Resampling.LANCZOS)

    return np.concatenate([np.asarray(first)[None], frames[:-1]])


def has_sound(path):
    """ffmpeg lists the streams of a file, and then fails because it was given nothing to write."""
    listed = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-i", str(path)], capture_output=True, timeout=60)

    return re.search(rb"Stream #\d+:\d+.*: Audio:", listed.stderr) is not None


def sound_of(path, folder):
    """The sound of a video as a WAV file, or None when it has none."""
    if not has_sound(path):
        return None

    track = os.path.join(folder, "sound.wav")
    result = run_ffmpeg(["-i", str(path), "-map", "0:a:0", "-c:a", "pcm_s16le", "-f", "wav", track])

    # Without this the clip would get a made-up sound, and nobody would know why.
    if result.returncode != 0:
        raise InputError(
            "The sound of the video could not be read. Try an MP4 file with AAC sound, or one without sound."
        )

    # A header and next to nothing after it.
    return track if os.path.getsize(track) > 1024 else None


def scale_of(path):
    """How many times smaller than the clip the add-on wants its guide. It says so in its file."""
    import mlx.core as mx

    _, metadata = mx.load(path, return_metadata=True)

    return int(metadata.get("reference_downscale_factor", 1))


def read(guide, *, width, height, count):
    """Before the model loads, so a file that does not fit ends the run at once."""
    guide.scale = scale_of(guide.path)
    frames = frames_of(guide.video, count=count, width=width // guide.scale, height=height // guide.scale)

    if guide.mode == "edit":
        guide.frames = edited(held(frames, length_of(len(frames), count)), guide.picture)
    else:
        guide.frames = held(frames, count)


def with_guide(base, guide):
    import mlx.core as mx
    from ltx_low_memory import a_few_frames_at_a_time

    from ltx_references import guide as guide_tokens
    from ltx_references import in_one_pass

    class Pipeline(base):
        def _stage1_video_conditionings(self, spatial_dims):
            pixels = mx.array(guide.frames).transpose(3, 0, 1, 2)[None].astype(mx.bfloat16) / 127.5 - 1
            a_few_frames_at_a_time(self.vae_encoder)
            latent = self.vae_encoder.encode(pixels)
            mx.eval(latent)

            return [*super()._stage1_video_conditionings(spatial_dims), guide_tokens(latent, downscale=guide.scale)]

        def generate_two_stage(self, **options):
            return in_one_pass(self, options, images=options.get("images"))

    return Pipeline
