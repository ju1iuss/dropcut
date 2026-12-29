"""Renders a finished edit from a detected drop."""
import json
import math
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np

from analyze import offset_at
from footage import FROM_GPU, gpu_scale, locate

WIDTH, HEIGHT = 1920, 1080
BITRATE = "16M"
FPS = 30000 / 1001

# Both zooms run on through the whole clip: when it cuts back to a camera, that one is a bit
# closer than before. anchor = the point that stays in place (the DJ). target = brightness
# before the contrast curve; after the grade it matches the median of hand-made edits (0.29).
# Set anchor and zoom to fit where your cameras stand.
CAMERAS = {
    "front": {"zoom": (1.12, 1.42), "anchor": (0.50, 0.50), "target": 0.28, "power": (0.70, 2.0)},
    "back": {"zoom": (1.45, 1.90), "anchor": (0.50, 0.40), "target": 0.37, "power": (0.46, 1.5)},
}


def plan_shots(drop, seed=0):
    """List of cuts on the beat, built backwards so everything lands on the drop.

    Modelled on hand-made edits: a long build-up (median 30 s), the back cam right before
    the drop, a hard cut to the front cam on the drop, then only about 6 s more.
    """
    rng = random.Random(seed + int(drop["time"]))
    bar = 240 / (drop.get("bpm") or 126)
    pre_bars = min(16, max(8, math.ceil((drop["break_s"] + 2 * bar) / bar / 4) * 4))

    shots = [("front", 0, 2), ("back", 2, 3)]  # (camera, from bar, to bar) relative to the drop
    at, camera = 0, "back"
    length = 2  # last shot before the drop
    while at > -pre_bars:
        start = max(at - length, -pre_bars)
        shots.insert(0, (camera, start, at))
        at = start
        camera = "front" if camera == "back" else "back"
        length = rng.choice([1, 2, 2, 2, 4])
    t0 = drop["time"]
    return [{"camera": c, "start": t0 + a * bar, "end": t0 + b * bar} for c, a, b in shots]


def write_cube(path, lift, contrast, saturation, tint, power=1.0, size=33):
    """Writes the look as a .cube file, so it works in CapCut or Resolve too."""
    grid = np.linspace(0, 1, size)
    b, g, r = np.meshgrid(grid, grid, grid, indexing="ij")
    rgb = np.stack([r, g, b], axis=-1).reshape(-1, 3)

    rgb = rgb ** power  # lifts the shadows, highlights stay
    rgb = np.clip((rgb - lift) / (1 - lift), 0, 1)  # lower the blacks
    s = rgb * rgb * (3 - 2 * rgb)  # soft S-curve
    rgb = rgb * (1 - contrast) + s * contrast
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722])
    rgb = luma[:, None] + (rgb - luma[:, None]) * saturation
    rgb = np.clip(rgb * np.array(tint), 0, 1)

    with open(path, "w") as f:
        f.write(f"LUT_3D_SIZE {size}\n")
        np.savetxt(f, rgb, fmt="%.5f")


def exposure_power(clips, times, camera):
    """Brightness correction for one shot, measured in the final framing.

    Uses the brightest colour channel instead of luma: red light hardly counts in luma and
    would be pushed until it clips. Only corrects part of the way, so it still gets brighter
    after the drop than in the break. Gamma instead of gain: with gain, the LED bars burn out
    before you can see the crowd.
    """
    cfg = CAMERAS[camera]
    z = cfg["zoom"][0]
    ax, ay = cfg["anchor"]
    crop = f"crop=iw/{z}:ih/{z}:(iw-iw/{z})*{ax}:(ih-ih/{z})*{ay}"
    values = []
    for t in times:
        where = locate(clips, t)
        if not where:
            continue
        clip, at = where
        raw = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", *FROM_GPU,
             "-ss", f"{at:.3f}", "-i", clip["path"], "-frames:v", "1",
             "-vf", f"{gpu_scale(clip, 1920, 1080)},{crop},scale=96:54,format=rgb24", "-f", "rawvideo", "-"],
            capture_output=True,
        ).stdout
        if raw:
            pixels = np.frombuffer(raw, np.uint8).reshape(54, 96, 3) / 255
            values.append(float(np.percentile(pixels.max(axis=2), 75)))
    if not values:
        return 1.0
    level = min(max(float(np.median(values)), 0.02), 0.95)
    want = cfg["target"] ** 0.75 * level ** 0.25
    return float(np.clip(math.log(want) / math.log(level), *cfg["power"]))


def zoom_filter(camera, first, frames, total):
    """Subpixel zoom. zoompan rounds to whole pixels and stutters on slow moves."""
    cfg = CAMERAS[camera]
    z0, z1 = cfg["zoom"]
    ax, ay = cfg["anchor"]

    # Crop to the widest framing first: saves time and keeps the resolution.
    win_w = int(3840 / z0) // 2 * 2
    win_h = int(2160 / z0) // 2 * 2
    x = int((3840 - win_w) * ax) // 2 * 2
    y = int((2160 - win_h) * ay) // 2 * 2

    rate = math.log(z1 / z0) / max(total - 1, 1)
    k = f"exp({rate * first:.8f}+{rate:.8f}*in)"
    px, py = f"(W*{ax}*(1-1/{k}))", f"(H*{ay}*(1-1/{k}))"
    qx, qy = f"({px}+W/{k})", f"({py}+H/{k})"
    corners = dict(x0=px, y0=py, x1=qx, y1=py, x2=px, y2=qy, x3=qx, y3=qy)
    persp = ":".join(f"{name}='{value}'" for name, value in corners.items())
    return (
        f"crop={win_w}:{win_h}:{x}:{y}",
        f"perspective=interpolation=linear:eval=frame:sense=source:{persp}",
    )


def render_segment(clip, at, frames, camera, first, total, lut, out):
    crop, persp = zoom_filter(camera, first, frames, total)
    # Every camera becomes 29.97 fps and 4K first, so zoom and framing fit whatever it filmed in.
    chain = ["fps=30000/1001", gpu_scale(clip, 3840, 2160), crop, "scale=2880:1620:flags=bilinear", f"lut3d={lut}", persp,
             f"scale={WIDTH}:{HEIGHT}:flags=bicubic", "format=yuv420p"]
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *FROM_GPU,
         "-ss", f"{at:.4f}", "-i", clip["path"], "-frames:v", str(frames), "-an",
         "-vf", ",".join(chain), "-r", "30000/1001",
         "-c:v", "h264_videotoolbox", "-b:v", BITRATE, "-allow_sw", "1",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         str(out)],
        check=True,
    )


def mux_audio(clips, start, duration, out):
    """Sound in one piece from one camera, brought to the target level without flattening the drop."""
    where = locate(clips, start)
    clip, at = where
    fades = f"afade=t=in:d=0.25,afade=t=out:st={duration - 0.35:.3f}:d=0.35"
    measure = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{at:.4f}", "-i", clip["path"],
         "-t", f"{duration:.4f}", "-vn", "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    peak = next((float(l.split("max_volume:")[1].split()[0]) for l in measure.splitlines()
                 if "max_volume:" in l), 0.0)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{at:.4f}", "-i", clip["path"],
         "-t", f"{duration:.4f}", "-vn", "-af", f"volume={-1.0 - peak:.2f}dB,{fades}",
         "-c:a", "aac", "-b:a", "256k", str(out)],
        check=True,
    )


def render_drop(drop, name, session, out_dir, work_dir):
    work = Path(work_dir) / name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    sync, cams, master = session["sync"], session["cameras"], session["master"]

    shots = plan_shots(drop)
    start, end = shots[0]["start"], shots[-1]["end"]
    total = round((end - start) * FPS)

    def to_camera(camera, t):
        return t if camera == master else t + offset_at(sync, t)

    powers = []
    for i, shot in enumerate(shots):
        a, b = shot["start"], shot["end"]
        times = [to_camera(shot["camera"], t) for t in (a + 0.2, (a + b) / 2, b - 0.2)]
        power = exposure_power(cams[shot["camera"]], times, shot["camera"])
        shot["lut"] = work / f"shot_{i:02d}.cube"
        write_cube(shot["lut"], power=power, **session["grade"][shot["camera"]])
        powers.append(round(power, 2))

    parts = []
    for i, shot in enumerate(shots):
        first = round((shot["start"] - start) * FPS)
        last = round((shot["end"] - start) * FPS)
        while first < last:  # a shot can run across the end of a file
            t = to_camera(shot["camera"], start + first / FPS)
            where = locate(cams[shot["camera"]], t)
            if not where:
                raise RuntimeError(f"{name}: {shot['camera']} has no picture at {t:.1f}s")
            clip, at = where
            left = clip["start"] + clip["duration"] - t
            frames = min(last - first, max(int(left * FPS) - 1, 1))
            part = work / f"part_{len(parts):03d}.mp4"
            render_segment(clip, at, frames, shot["camera"], first, total, shot["lut"], part)
            parts.append(part)
            first += frames

    listing = work / "parts.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts))
    audio = work / "audio.m4a"
    mux_audio(cams[master], start, end - start, audio)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    final = Path(out_dir) / f"{name}.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", str(listing), "-i", str(audio), "-map", "0:v", "-map", "1:a", "-c", "copy",
         "-movflags", "+faststart", "-shortest", str(final)],
        check=True,
    )
    shutil.rmtree(work)
    return {
        "file": str(final),
        "seconds": round(end - start, 2),
        "drop_at": round(drop["time"] - start, 2),
        "shots": [(s["camera"], round(s["start"] - start, 2)) for s in shots],
        "powers": powers,
    }
