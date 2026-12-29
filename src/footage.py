"""Reads a camera folder: sorts the clips, joins them into one timeline, extracts the sound."""
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SR = 11025  # enough for kick, bass and sync, keeps the arrays small
MAX_GAP = 1800  # seconds; a bigger gap means another recording (like a test clip in the afternoon)

FROM_GPU = ["-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld"]


def gpu_scale(clip, width, height):
    """Scales on the graphics chip, five times faster with 8K footage. Needs FROM_GPU before the input."""
    return f"scale_vt={width}:{height},hwdownload,format={clip['pixels']}"


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


def tc_seconds(tc, num, den):
    """SMPTE timecode to real seconds, including drop-frame (';')."""
    h, m, s, f = (int(x) for x in re.split(r"[:;.]", tc))
    nominal = round(num / den)
    frames = (3600 * h + 60 * m + s) * nominal + f
    if ";" in tc:
        minutes = 60 * h + m
        frames -= 2 * (minutes - minutes // 10)
    return frames * den / num


def scan(folder):
    """All clips of a camera folder. Returns the longest unbroken chain."""
    clips = []
    files = [p for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in (".mp4", ".mov") and p.name[0] != "."]
    if not files:
        raise SystemExit(f"No .mp4 or .mov files in {folder}")
    for path in files:
        info = probe(path)
        video = next(s for s in info["streams"] if s["codec_type"] == "video")
        num, den = (int(x) for x in video["r_frame_rate"].split("/"))
        tc = video.get("tags", {}).get("timecode") or info["format"].get("tags", {}).get("timecode")
        if not tc and len(files) > 1:
            raise SystemExit(f"{path.name} has no timecode, so dropcut cannot tell how the clips of this camera follow "
                             "each other. Join them into one file first, or use only one clip per camera.")
        tc = tc or "00:00:00:00"
        clips.append({
            "path": str(path),
            "duration": float(info["format"]["duration"]),
            "fps_num": num,
            "fps_den": den,
            "tc": tc,
            "pixels": "p010le" if "10" in video.get("pix_fmt", "") else "nv12",
            "tc_start": tc_seconds(tc, num, den),
            "camera": info["format"].get("tags", {}).get("encoder", ""),
        })

    # By timecode, not by file name: the file clock of the Action 6 sometimes jumps.
    if max(c["tc_start"] for c in clips) - min(c["tc_start"] for c in clips) > 12 * 3600:
        for clip in clips:  # the timecode ran past midnight
            if clip["tc_start"] < 12 * 3600:
                clip["tc_start"] += 24 * 3600
    clips.sort(key=lambda c: c["tc_start"])

    chains, chain = [], []
    for clip in clips:
        if chain:
            prev = chain[-1]
            gap = clip["tc_start"] - (prev["tc_start"] + prev["duration"])
            if not -5 < gap < MAX_GAP:
                chains.append(chain)
                chain = []
        chain.append(clip)
    chains.append(chain)
    best = max(chains, key=lambda c: sum(x["duration"] for x in c))

    t0 = best[0]["tc_start"]
    for clip in best:
        clip["start"] = clip["tc_start"] - t0  # position on the timeline of the camera
    return best


def extract_clip(clip, out):
    if out.exists():
        return
    tmp = out.with_suffix(".tmp")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", clip["path"],
         "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "s16le", str(tmp)],
        check=True,
    )
    tmp.rename(out)


def load_audio(clips, cache_dir, label):
    """Sound of the whole chain as one array on the camera timeline (gaps are silence)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    final = cache_dir / f"{label}.npy"
    if final.exists():
        return np.load(final, mmap_mode="r")

    parts = [cache_dir / f"{label}_{i:02d}.pcm" for i in range(len(clips))]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(extract_clip, clips, parts))

    last = clips[-1]
    audio = np.zeros(int((last["start"] + last["duration"]) * SR) + SR, dtype=np.float32)
    for clip, part in zip(clips, parts):
        pcm = np.fromfile(part, dtype=np.int16).astype(np.float32) / 32768
        at = int(round(clip["start"] * SR))
        audio[at:at + len(pcm)] = pcm[: len(audio) - at]
    np.save(final, audio)
    for part in parts:
        part.unlink()
    return np.load(final, mmap_mode="r")


def covers(clips, start, end):
    """Does the camera have picture all the way from start to end?"""
    t = start
    while t < end:
        where = locate(clips, t)
        if not where:
            return False
        clip, _ = where
        t = clip["start"] + clip["duration"] + 0.1
    return True


def locate(clips, t):
    """Camera time -> (clip, second in the clip). None if t lies in a gap."""
    for clip in clips:
        if clip["start"] <= t < clip["start"] + clip["duration"]:
            return clip, t - clip["start"]
    return None
