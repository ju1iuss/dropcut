"""Lines up two cameras by their sound and finds the drops."""
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import butter, fftconvolve, find_peaks, sosfilt

from footage import FROM_GPU, SR, gpu_scale, locate

HOP = 512  # about 46 ms per analysis step
ENV_RATE = 100  # Hz, envelope for the rough sync


def envelope(x, rate=ENV_RATE):
    """Onset envelope: where it suddenly gets louder (kicks, snares)."""
    step = SR // rate
    n = len(x) // step
    energy = np.add.reduce(np.asarray(x[: n * step], dtype=np.float32).reshape(n, step) ** 2, axis=1)
    log = np.log10(energy + 1e-6)
    onset = np.maximum(np.diff(log, prepend=log[0]), 0)
    return (onset - onset.mean()).astype(np.float32)


def correlate(a, b):
    """Cross-correlation. A peak at lag L means a[i] matches b[i + L]."""
    corr = fftconvolve(b, a[::-1], mode="full")
    lags = np.arange(len(corr)) - (len(a) - 1)
    return lags, corr


def find_offset(front, back):
    """back_time = front_time + offset. Roughly over the whole night, then precisely every few minutes."""
    env_f, env_b = envelope(front), envelope(back)
    lags, corr = correlate(env_f, env_b)
    coarse = lags[int(np.argmax(corr))] * (SR // ENV_RATE) / SR

    # Local measurements: camera clocks drift, one offset is not enough for 3.5 hours.
    points = []
    win = 40 * SR
    length = len(front) / SR
    times = np.arange(120, length - 120, 300) if length > 540 else np.linspace(0, max(length - 40, 0), 5)
    for t in times:
        i = int(t * SR)
        j = i + int(coarse * SR)
        margin = int(0.2 * SR)  # less than a beat, or it locks on one beat off
        if j - margin < 0 or j + win + margin > len(back):
            continue
        a = np.diff(np.asarray(front[i:i + win], dtype=np.float32))
        b = np.diff(np.asarray(back[j - margin:j + win + margin], dtype=np.float32))
        if a.std() < 1e-4 or b.std() < 1e-4:
            continue
        lag, c = correlate(a, b)
        keep = (lag >= 0) & (lag <= 2 * margin)
        c = c[keep]
        best = int(np.argmax(c))
        sharp = c[best] / (np.median(np.abs(c)) + 1e-9)
        points.append((float(t), coarse + (best - margin) / SR, float(sharp)))

    if len(points) < 3:
        raise SystemExit("Could not line up the cameras. They need at least a minute of sound in common.")
    pts = np.array(points)
    good = pts[:, 2] >= np.median(pts[:, 2]) * 0.5
    for _ in range(4):  # drop the outliers, fit the line again
        slope, base = np.polyfit(pts[good, 0], pts[good, 1], 1)
        residual = pts[:, 1] - (base + slope * pts[:, 0])
        good = good & (np.abs(residual) < max(0.012, 2.5 * residual[good].std()))
    return {
        "coarse": float(coarse),
        "base": float(base),
        "slope": float(slope),
        "points": len(pts),
        "used": int(good.sum()),
        "residual_ms": float(residual[good].std() * 1000),
    }


def offset_at(sync, t):
    """other_time = master_time + offset_at(t), calibrated on light."""
    return sync["base"] + sync["slope"] * t + sync.get("light_base", 0.0) + sync.get("light_slope", 0.0) * t


def light_signal(clips, t, seconds):
    """Brightness of the upper half of the picture over time: walls and ceiling show every light change."""
    where = locate(clips, t)
    if not where:
        return None, None
    clip, at = where
    raw = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", *FROM_GPU,
         "-ss", f"{at:.3f}", "-i", clip["path"], "-t", str(seconds),
         "-vf", f"{gpu_scale(clip, 640, 360)},scale=64:36,format=gray", "-f", "rawvideo", "-"],
        capture_output=True,
    ).stdout
    if len(raw) < 64 * 36 * 200:
        return None, None
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 36, 64).astype(np.float32)
    fps = clip["fps_num"] / clip["fps_den"]
    return np.diff(frames[:, :14].mean(axis=(1, 2))), fps


def light_lag(master, other, sync, t, seconds=30, reach=12):
    """Seconds the pictures are still off after the sync by sound."""
    with ThreadPoolExecutor(2) as pool:
        a_job = pool.submit(light_signal, master, t, seconds)
        b_job = pool.submit(light_signal, other, t + sync["base"] + sync["slope"] * t, seconds)
        (a, fps), (b, _) = a_job.result(), b_job.result()
    if a is None or b is None:
        return None
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    lags = np.arange(-reach, reach + 1)
    corr = np.array([
        np.corrcoef(a[max(0, -lag):n - max(0, lag)], b[max(0, lag):n - max(0, -lag)])[0, 1]
        for lag in lags
    ])
    i = int(np.argmax(corr))
    if corr[i] < 0.35 or i in (0, len(lags) - 1):
        return None
    y0, y1, y2 = corr[i - 1], corr[i], corr[i + 1]
    return float((lags[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)) / fps)


def calibrate_light(master, other, sync, tries=7):
    """Sound tells when the noise arrived. Light tells when it really happened.

    One camera has line audio, the other hears the room, so the sound needs time to travel,
    and the picture clocks drift differently from the audio. That is why this fits a line
    through several light measurements instead of using one fixed value.
    """
    end = master[-1]["start"] + master[-1]["duration"]
    points = []
    for t in np.linspace(300, end - 300, tries):
        lag = light_lag(master, other, sync, float(t))
        if lag is not None:
            points.append((float(t), lag))
    sync["light_points"] = len(points)
    if len(points) >= 3:
        ts, lags = np.array(points).T
        keep = np.abs(lags - np.median(lags)) < 0.1
        slope, base = np.polyfit(ts[keep], lags[keep], 1)
        sync["light_base"], sync["light_slope"] = float(base), float(slope)
    elif points:
        sync["light_base"], sync["light_slope"] = float(np.median([p[1] for p in points])), 0.0
    return sync


def band_filter(x, low, high):
    sos = butter(4, [low, high], btype="bandpass", fs=SR, output="sos")
    return sosfilt(sos, x)


def band_db(x, low, high):
    y = band_filter(np.asarray(x, dtype=np.float32), low, high)
    n = len(y) // HOP
    power = (y[: n * HOP].reshape(n, HOP) ** 2).mean(axis=1)
    return 10 * np.log10(power + 1e-10)


def smooth(x, seconds):
    k = max(1, int(seconds * SR / HOP))
    return np.convolve(x, np.ones(k) / k, mode="same")


def clarity(x):
    """Treble against bass. The clean track has 10+ dB more treble, the other one sounds muffled."""
    high, low = band_db(x, 3000, 5000), band_db(x, 40, 100)
    active = low > np.percentile(low, 60) - 30  # gaps where the camera was off do not count
    return float(np.median((high - low)[active]))


def snap_to_kick(x, at, bpm):
    """Snaps the rough drop time to the first kick, using the grid of kicks after it."""
    step = 55  # 5 ms
    i0 = max(0, int((at - 3) * SR))
    y = band_filter(np.asarray(x[i0:int((at + 10) * SR)], dtype=np.float32), 35, 150)
    n = len(y) // step
    env = np.sqrt((y[: n * step].reshape(n, step) ** 2).mean(axis=1))
    rate = SR / step
    onset = np.maximum(np.diff(np.log10(env + 1e-5), prepend=0), 0)
    beat = 60 / bpm * rate
    origin = (at - i0 / SR) * rate

    # Phase of the grid: where are the kicks in the 8 seconds after the drop?
    scores = []
    for phase in range(int(beat)):
        hits = (origin + phase + beat * np.arange(16)).astype(int)
        hits = hits[hits < len(onset) - 2]
        scores.append(sum(onset[h - 2:h + 3].max() for h in hits))
    phase = int(np.argmax(scores))

    # The grid line with the biggest jump from before to after is the first kick.
    best, grid = -1e9, at
    for k in range(-4, 5):
        g = origin + phase + k * beat
        a, b = int(g - beat), int(g + beat)
        if a < 0 or b >= len(env):
            continue
        jump = 20 * np.log10((env[int(g):b].mean() + 1e-6) / (env[a:int(g)].mean() + 1e-6))
        if jump > best:
            best, grid = jump, g
    return i0 / SR + grid / rate


def first_bass(x, t):
    """Exact entry: the first moment from which the bass stays up."""
    step = 55  # 5 ms
    i0 = max(0, int((t - 0.8) * SR))
    y = band_filter(np.asarray(x[i0:int((t + 1.6) * SR)], dtype=np.float32), 35, 150)
    n = len(y) // step
    env = np.sqrt((y[: n * step].reshape(n, step) ** 2).mean(axis=1))
    rate = SR / step
    quiet = np.median(env[:int(0.5 * rate)])
    loud = np.percentile(env[int(1.0 * rate):], 80)
    above = env > np.sqrt(max(quiet, 1e-5) * loud)
    hold = int(0.15 * rate)
    for i in range(int(0.1 * rate), n - hold):
        if above[i] and above[i:i + hold].mean() > 0.6:
            return (i0 + i * step) / SR
    return t


def kick_grid(x, at, seconds=24, lo=118, hi=150):
    """Tempo and regularity from the kicks after the drop.

    Compares over 1, 2, 4, 8 and 16 beats: a single beat easily tips over to 5/4 of the
    tempo, 16 beats get it right to a fraction of a BPM.
    """
    step = 55  # 5 ms
    y = band_filter(np.asarray(x[int(at * SR):int((at + seconds) * SR)], dtype=np.float32), 35, 150)
    n = len(y) // step
    if n < 800:
        return None, 0.0
    env = np.sqrt((y[: n * step].reshape(n, step) ** 2).mean(axis=1))
    onset = np.maximum(np.diff(np.log10(env + 1e-5)), 0)
    onset = onset - onset.mean()
    spectrum = np.fft.rfft(onset, 2 * len(onset))
    ac = np.fft.irfft(spectrum * np.conj(spectrum))[: len(onset)]
    rate = SR / step
    bpms = np.arange(lo, hi, 0.05)
    multiples = [m for m in (1, 2, 4, 8, 16) if 60 / lo * m * rate < len(ac) - 1]
    scores = sum(ac[np.round(60 / bpms * m * rate).astype(int)] for m in multiples)
    best = int(np.argmax(scores))
    return float(bpms[best]), float(scores[best] / (np.median(np.abs(scores)) + 1e-9))


def detect_drops(x, min_jump=6.0, min_gap=25.0):
    """Drop = the bass comes back suddenly and stays, relative to the mids.

    Using the ratio instead of the level also works when the camera sets its own gain
    or the microphone runs into its limit in the club.
    """
    low = band_db(x, 35, 150)
    mid = band_db(x, 300, 2000)
    balance = smooth(low, 0.35) - smooth(mid, 0.35)
    rate = SR / HOP
    pre, post = int(5 * rate), int(5 * rate)

    # Median filter over sliding windows, with strides instead of a loop.
    from numpy.lib.stride_tricks import sliding_window_view as windows
    before = np.median(windows(balance, pre)[::2], axis=1)
    after = np.median(windows(balance, post)[::2], axis=1)
    m = min(len(before), len(after) - pre // 2)
    jump = after[pre // 2:pre // 2 + m] - before[:m]  # jump[k]: centre at k*2 + pre
    times = (np.arange(m) * 2 + pre) / rate

    peaks, _ = find_peaks(jump, height=min_jump, distance=int(min_gap * rate / 2))
    drops = []
    for p in peaks:
        rough = times[p]
        if rough < 6 or rough > len(balance) / rate - 12:
            continue
        i0, i1 = int((rough - 2.5) * rate), int((rough + 2.5) * rate)
        fine = smooth(low, 0.09)[i0:i1]
        step = fine[int(0.25 * rate):] - fine[:-int(0.25 * rate)]
        at = (i0 + int(np.argmax(step)) + int(0.25 * rate)) / rate

        # How long was the break? Walk back until the full level returns.
        full = np.median(balance[int(at * rate):int((at + 8) * rate)])
        i = int(at * rate) - int(rate)
        floor = max(0, int((at - 90) * rate))
        below = smooth(balance, 1.5) < full - 4
        while i > floor and below[i]:
            i -= 1
        drops.append({
            "time": float(at),
            "jump_db": float(jump[p]),
            "break_s": float(at - i / rate),
            "level_db": float(np.median(smooth(low, 0.35)[int(at * rate):int((at + 6) * rate)])),
        })

    for drop in drops:
        bpm, regular = kick_grid(x, drop["time"])
        drop["regular"] = regular
        drop["bpm"] = bpm or 128.0
        drop["time"] = float(first_bass(x, snap_to_kick(x, drop["time"], drop["bpm"])))
    return drops, {"low": low, "mid": mid, "balance": balance, "jump": jump, "times": times}
