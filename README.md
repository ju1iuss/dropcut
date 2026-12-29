# dropcut

Film a DJ set with two cameras. dropcut finds the drops and cuts them into finished clips.

![The bass goes quiet, comes back at the drop, and both cameras are cut around that point](docs/how-it-works.svg)

A drop is the moment the bass comes back after a break. dropcut listens for it, shows you a short preview of every drop, and you pick the good ones. The rest happens on its own: syncing the cameras, cutting on the beat, zoom, colours and sound.

## Install

You need a Mac, [Homebrew](https://brew.sh) and Python 3. Open Terminal and paste this:

```bash
brew install ffmpeg && git clone https://github.com/ju1iuss/dropcut.git && cd dropcut
```

## Use

**1. Sort your footage.** One folder per set, with one folder per camera inside:

```
MY SET
├── Front    clips from the camera facing the DJ
└── Back     clips from the camera behind the DJ
```

**2. Find the drops.** Tip: drag the folder into Terminal instead of typing the path.

```bash
./dropcut review "/Volumes/SSD/MY SET"
```

A page with all previews opens in your browser. Space plays, X picks.

**3. Render your picks.** The page has a button that copies the command for you. It looks like this:

```bash
./dropcut render "/Volumes/SSD/MY SET" --drops 3,7,12
```

The clips land in `MY SET/DROPS`, in 1080p with sound.

## What footage works

- Two cameras that both recorded sound, in 16:9
- `.mp4` or `.mov`. A phone works too, as one long clip.
- Several clips per camera need a timecode, so dropcut knows their order. Most action cams write one.
- Built with footage from two DJI action cams in 4K and 8K. Other sizes and frame rates are converted to 1080p at 30 fps.

## Change the look

| What | Where |
| --- | --- |
| Colours and contrast | `GRADE` in `src/cli.py` |
| Zoom and framing | `CAMERAS` in `src/render.py` |

The music in your set belongs to whoever made it. Check that before you post a clip.

[MIT license](LICENSE).
