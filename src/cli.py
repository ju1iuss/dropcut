#!/usr/bin/env python3
"""Drop edits from the front and back cam of a DJ set.

  ./dropcut review "/Volumes/SSD/MY SET"                   find the drops, build the page to pick from
  ./dropcut render "/Volumes/SSD/MY SET" --drops 3,7,12    render the ones you picked
  ./dropcut render "/Volumes/SSD/MY SET" --top 30          render the 30 strongest
"""
import argparse
import json
import re
import webbrowser
from pathlib import Path

from analyze import calibrate_light, clarity, detect_drops, find_offset, offset_at
from footage import covers, load_audio, scan
from render import plan_shots

ROOT = Path(__file__).resolve().parent.parent
MIN_JUMP = 9.0
MIN_BREAK = 8.0
MIN_REGULAR = 8.0  # without a steady kick it is a bass swell, not a drop
STRONG_JUMP = 25.0

# The look, matched against hand-made edits. Tweak it here.
GRADE = {
    "front": dict(lift=0.045, contrast=0.38, saturation=0.98, tint=(0.97, 0.90, 0.90)),
    "back": dict(lift=0.055, contrast=0.30, saturation=1.15, tint=(1.0, 0.82, 0.80)),
}


def camera_folder(session, label, names):
    for path in sorted(Path(session).rglob("*")):
        if path.is_dir() and any(re.fullmatch(n, path.name, re.I) for n in names):
            return path
    raise SystemExit(f'No folder called "{label}" in {session}')


def cache_dir(session):
    slug = re.sub(r"[^a-z0-9]+", "-", Path(session).name.lower()).strip("-")
    return ROOT / "cache" / slug


def analyze(session, force=False):
    cache = cache_dir(session)
    cache.mkdir(parents=True, exist_ok=True)
    state = cache / "session.json"
    if state.exists() and not force:
        return json.loads(state.read_text())

    front_dir = camera_folder(session, "Front", [r"front.*", r"dji action"])
    back_dir = camera_folder(session, "Back", [r"back.*", r"dji back"])
    cams = {"front": scan(front_dir), "back": scan(back_dir)}
    audio = {name: load_audio(clips, cache, name) for name, clips in cams.items()}
    for name, clips in cams.items():
        print(f"{name}: {len(clips)} clips, {(clips[-1]['start'] + clips[-1]['duration']) / 3600:.2f} h")

    scores = {name: clarity(audio[name]) for name in cams}
    master = max(scores, key=scores.get)
    other = "back" if master == "front" else "front"
    print(f"Clean audio: {master} (clarity front {scores['front']:.0f} dB, back {scores['back']:.0f} dB)")

    sync_file = cache / "sync.json"
    if sync_file.exists():
        sync = json.loads(sync_file.read_text())
    else:
        sync = calibrate_light(cams[master], cams[other], find_offset(audio[master], audio[other]))
        sync_file.write_text(json.dumps(sync, indent=1))
    print(f"Sync: {other} = {master} {sync['base']:+.3f} s, Drift {sync['slope'] * 3.6e6:+.0f} ms/h, "
          f"{sync['used']}/{sync['points']} points, spread {sync['residual_ms']:.1f} ms, "
          f"light {sync.get('light_base', 0) * 1000:+.0f} ms {sync.get('light_slope', 0) * 3.6e6:+.0f} ms/h "
          f"({sync['light_points']} points)")

    found, _ = detect_drops(audio[master])
    # Loose on purpose: good drops had a jump of 10-33 dB after a break of 8-58 s.
    # A stricter filter would throw good moments away, and a human picks in the end.
    drops = []
    for drop in found:
        strong = drop["jump_db"] >= STRONG_JUMP  # a jump like this stays, even without a long break or a clear kick
        if not strong and (drop["jump_db"] < MIN_JUMP or drop["break_s"] < MIN_BREAK or drop["regular"] < MIN_REGULAR):
            continue
        shots = plan_shots(drop)
        start, end = shots[0]["start"], shots[-1]["end"]
        if covers(cams[master], start, end) and covers(
            cams[other], start + offset_at(sync, start), end + offset_at(sync, end)
        ):
            drop["score"] = drop["jump_db"] + min(drop["break_s"], 30) / 3
            drops.append(drop)
    drops.sort(key=lambda d: d["score"], reverse=True)
    for i, drop in enumerate(drops, 1):
        drop["id"] = i
    print(f"{len(found)} bass jumps, {len(drops)} of them drops covered by both cameras")

    result = {"session": str(session), "cameras": cams, "master": master, "other": other,
              "sync": sync, "drops": drops, "grade": GRADE}
    state.write_text(json.dumps(result, indent=1))
    return result


def render(session, top, ids, out, force=False):
    from render import render_drop, write_cube

    state = analyze(session)
    state["grade"] = GRADE
    looks = ROOT / "looks"
    looks.mkdir(exist_ok=True)
    for camera, grade in GRADE.items():  # the base look, for CapCut or Resolve too
        write_cube(looks / f"{camera}.cube", **grade)
    drops = state["drops"]
    chosen = [d for d in drops if d["id"] in ids] if ids else drops[:top]
    out = Path(out) if out else Path(session) / "DROPS"
    work = ROOT / "tmp"
    for n, drop in enumerate(chosen, 1):
        name = f"drop_{drop['id']:02d}"
        if (out / f"{name}.mp4").exists() and not force:  # an interrupted run continues here
            print(f"[{n}/{len(chosen)}] {name}: already done", flush=True)
            continue
        result = render_drop(drop, name, state, out, work)
        print(f"[{n}/{len(chosen)}] {name}: {result['seconds']} s, drop at {result['drop_at']} s", flush=True)
    print(f"Done: {out}")


def review(session):
    from review import build

    state = analyze(session)
    out = Path(session) / "DROPS"
    command = f'"{ROOT}/dropcut" render "{session}" --drops {{ids}}'
    page = build(state, GRADE, command, out)
    print(f"Pick your drops: {page}")
    webbrowser.open(page.resolve().as_uri())


def main():
    parser = argparse.ArgumentParser(prog="dropcut", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze", help="only find the drops")
    a.add_argument("session")
    a.add_argument("--force", action="store_true")
    v = sub.add_parser("review", help="find the drops and build the page to pick from")
    v.add_argument("session")
    r = sub.add_parser("render", help="render drops")
    r.add_argument("session")
    r.add_argument("--top", type=int, default=30)
    r.add_argument("--drops", default="")
    r.add_argument("--out", default="")
    r.add_argument("--force", action="store_true", help="render finished clips again, e.g. after changing the look")
    args = parser.parse_args()

    if args.command == "analyze":
        analyze(args.session, args.force)
    elif args.command == "review":
        review(args.session)
    else:
        ids = {int(x) for x in args.drops.split(",") if x}
        render(args.session, args.top, ids, args.out, args.force)


if __name__ == "__main__":
    main()
