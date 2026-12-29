"""Short previews of all candidates, and a page to listen through them."""
import html
import json
import subprocess
from pathlib import Path

from analyze import offset_at
from footage import FROM_GPU, gpu_scale, locate
from render import write_cube

BEFORE, AFTER = 3.5, 4.5  # seconds around the drop


def clock(seconds):
    return f"{int(seconds // 3600)}:{int(seconds % 3600 // 60):02d}:{int(seconds % 60):02d}"


def make_proxy(drop, state, lut_dir, out):
    """Front and back side by side, with the clean sound."""
    master, cams, sync = state["master"], state["cameras"], state["sync"]
    start = drop["time"] - BEFORE

    def at(camera):
        t = start if camera == master else start + offset_at(sync, start)
        return locate(cams[camera], t)

    front, back = at("front"), at("back")
    if not front or not back:
        return False
    length = BEFORE + AFTER
    inputs = []
    for clip, seek in (front, back):
        inputs += [*FROM_GPU, "-ss", f"{seek:.3f}", "-t", f"{length}", "-i", clip["path"]]
    graph = (f"[0:v]{gpu_scale(front[0], 640, 360)},lut3d={lut_dir}/front.cube[a];"
             f"[1:v]{gpu_scale(back[0], 640, 360)},lut3d={lut_dir}/back.cube[b];"
             "[a][b]hstack=inputs=2:shortest=1,fps=30000/1001,format=yuv420p[v]")
    audio = "1:a:0" if master == "back" else "0:a:0"
    done = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
         "-filter_complex", graph, "-map", "[v]", "-map", audio,
         "-c:v", "h264_videotoolbox", "-b:v", "2500k", "-c:a", "aac", "-b:a", "128k",
         "-shortest", "-movflags", "+faststart", str(out)],
    )
    if done.returncode:
        return False
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{BEFORE + 0.6}", "-i", str(out),
         "-frames:v", "1", "-q:v", "4", str(out.with_suffix(".jpg"))],
    )
    return True


def build(state, grade, command, out_dir):
    out_dir = Path(out_dir)
    proxies = out_dir / "preview"
    proxies.mkdir(parents=True, exist_ok=True)
    lut_dir = proxies.parent / ".luts"
    lut_dir.mkdir(exist_ok=True)
    write_cube(lut_dir / "front.cube", power=0.85, **grade["front"])
    write_cube(lut_dir / "back.cube", power=0.58, **grade["back"])

    items = []
    drops = state["drops"]
    for n, drop in enumerate(drops, 1):
        name = f"drop_{drop['id']:02d}.mp4"
        path = proxies / name
        if not path.exists() and not make_proxy(drop, state, lut_dir, path):
            continue
        items.append({
            "id": drop["id"], "time": drop["time"], "clock": clock(drop["time"]),
            "bpm": round(drop["bpm"]), "jump": round(drop["jump_db"]), "src": f"preview/{name}",
        })
        print(f"[{n}/{len(drops)}] {name}", flush=True)

    page = (Path(__file__).parent / "review.template.html").read_text()
    page = page.replace("__TITLE__", html.escape(Path(state["session"]).name))
    page = page.replace("__ITEMS__", json.dumps(items))
    page = page.replace("__COMMAND__", json.dumps(command))
    target = out_dir / "review.html"
    target.write_text(page)
    return target
