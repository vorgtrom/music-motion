"""Split a track into stems with Demucs and write analysis.json for index.html.

usage: python analyze.py song.mp3            -> analysis.json next to this file
       python analyze.py selftest            -> checks onset + beat detection on synthetic drums
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

FPS = 60
SHAPES = ["ring", "spiral", "fan", "tower", "burst", "crown", "string"]


def load_audio(path, sr):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()


def separate(wav, sr):
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    x = torch.from_numpy((wav - mean) / std)[None]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        out = apply_model(model, x, device=device, split=True, overlap=0.25, progress=True)[0]
    out = out.cpu().numpy() * std + mean
    return {name: out[i].mean(0) for i, name in enumerate(model.sources)}  # mono per stem


def rms_env(x, sr, smooth=0.25):
    hop = sr // FPS
    n = len(x) // hop
    frames = x[: n * hop].reshape(n, hop)
    env = np.sqrt((frames ** 2).mean(1))
    for i in range(1, n):  # one-pole smoothing so curves read as motion, not jitter
        env[i] = smooth * env[i] + (1 - smooth) * env[i - 1]
    return env / (np.percentile(env, 98) + 1e-9)


def band(x, sr, lo=None, hi=None):
    if lo and hi:
        sos = butter(4, [lo, hi], "bandpass", fs=sr, output="sos")
    elif hi:
        sos = butter(4, hi, "lowpass", fs=sr, output="sos")
    else:
        sos = butter(4, lo, "highpass", fs=sr, output="sos")
    return sosfilt(sos, x)


def onsets(x, sr, min_gap=0.09, k=1.5):
    """Hit times + strength (0..1) from a band-limited drum signal."""
    env = rms_env(x, sr, smooth=1.0)
    flux = np.maximum(np.diff(env, prepend=env[0]), 0)
    w = FPS  # 1 s adaptive threshold window
    pad = np.pad(flux, w // 2, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, w + 1)[: len(flux)]
    thresh = win.mean(1) + k * win.std(1) + 0.02
    hits, last = [], -1e9
    for i in range(1, len(flux) - 1):
        if flux[i] > thresh[i] and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1] and i / FPS - last >= min_gap:
            hits.append([i / FPS, float(flux[i])])
            last = i / FPS
    if hits:
        top = max(s for _, s in hits)
        hits = [[round(t, 3), round(min(1.0, s / top * 1.5), 2)] for t, s in hits]
    return hits


def novelty(drums, sr):
    """Drum onset strength per frame: rises in low-band (kick) plus mid-band (snare) loudness."""
    nov = 0
    for x in (band(drums, sr, hi=150), band(drums, sr, lo=150, hi=4000)):
        env = rms_env(x, sr, smooth=1.0)
        nov = nov + np.maximum(np.diff(env, prepend=env[0]), 0)
    return np.convolve(nov, np.hanning(7), "same")  # a little slack so the comb below can land on it


def beat_grid(nov, kick, duration):
    """Tempo, beat times and bar (downbeat) times, assuming a steady tempo in 4/4.

    ponytail: one tempo for the whole song; songs that speed up or change metre drift. Needs a tracker if that matters.
    """
    n = len(nov)
    x = nov - nov.mean()
    ac = np.fft.irfft(np.abs(np.fft.rfft(x, 2 * n)) ** 2)[:n]  # autocorrelation
    lo, hi = int(FPS * 60 / 180), int(FPS * 60 / 70)
    lags = np.arange(lo, hi + 1)
    prefer = np.exp(-0.5 * (np.log2(60 * FPS / lags / 120) / 0.9) ** 2)  # tie-break toward ~120 bpm
    p0 = lags[np.argmax(ac[lo:hi + 1] * prefer)]
    # refine period to 1/100 frame and find the phase: whichever comb of beats sits on the most onset energy
    frames = np.arange(n)
    best = (-1.0, p0, 0.0)
    for period in np.arange(p0 - 1, p0 + 1, 0.01):
        k = np.arange(int(n / period) + 1)
        phases = np.arange(0, period, 0.5)
        pos = phases[:, None] + period * k[None, :]
        score = np.where(pos < n - 1, np.interp(pos, frames, nov), 0).sum(1)
        i = int(np.argmax(score))
        if score[i] > best[0]:
            best = (float(score[i]), float(period), float(phases[i]))
    _, period, phase = best
    beats = np.arange(phase, duration * FPS, period) / FPS
    # downbeat: of the four ways to group beats into bars, the one whose first beats carry the most kick
    kick_at = lambda ts: np.interp(np.asarray(ts) * FPS, frames, kick).sum()
    first = max(range(4), key=lambda m: kick_at(beats[m::4]))
    return 60 * FPS / period, beats, beats[first::4]


def main(src):
    sr = 44100
    wav = load_audio(src, sr)
    stems = separate(wav, sr)
    drums = stems["drums"]
    duration = wav.shape[1] / sr
    kick_env = rms_env(band(drums, sr, hi=150), sr, smooth=1.0)
    bpm, beats, bars = beat_grid(novelty(drums, sr), np.maximum(np.diff(kick_env, prepend=0), 0), duration)
    r = lambda a: [round(float(v), 3) for v in np.clip(a, 0, 1.5)]
    out = {
        "audio": Path(src).name,
        "duration": round(duration, 3),
        "fps": FPS,
        "tempo": round(bpm, 2),
        "beats": [round(float(b), 3) for b in beats],
        "bars": [round(float(b), 3) for b in bars],
        "env": {
            "energy": r(rms_env(wav.mean(0), sr)),
            "bass": r(rms_env(stems["bass"], sr)),
            "vocal": r(rms_env(stems["vocals"], sr)),
            "keys": r(rms_env(stems["other"], sr)),
        },
        # htdemucs has one drum stem; split it by frequency band
        "hits": {
            "kick": onsets(band(drums, sr, hi=120), sr, min_gap=0.15),
            "snare": onsets(band(drums, sr, lo=180, hi=2500), sr, min_gap=0.15),
            "hats": onsets(band(drums, sr, lo=7000), sr, min_gap=0.07),
        },
        # ponytail: equal-length sections; the page snaps each one to the nearest bar line. Edit by hand to follow the song
        "sections": [{"t": round(i * duration / len(SHAPES), 2), "shape": s} for i, s in enumerate(SHAPES)],
    }
    dest = Path(__file__).with_name("analysis.json")
    dest.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {dest} ({duration:.1f}s, {bpm:.1f} bpm, {len(bars)} bars, " + ", ".join(f"{k}:{len(v)}" for k, v in out["hits"].items()) + " hits)")
    print(f"copy {Path(src).name} next to index.html if it isn't there")


def selftest():
    sr = 44100
    t = np.arange(sr * 4) / sr
    x = np.random.default_rng(0).normal(0, 0.005, len(t))
    clicks = [0.5, 1.0, 1.75, 2.5, 3.25]
    for c in clicks:
        i = int(c * sr)
        x[i : i + 2000] += np.sin(2 * np.pi * 60 * t[:2000]) * np.exp(-t[:2000] * 40)
    got = [h[0] for h in onsets(band(x, sr, hi=120), sr)]
    assert len(got) == len(clicks), got
    assert all(abs(g - c) < 0.05 for g, c in zip(got, clicks)), got
    print("onsets ok", got)

    # beat grid: 20 s of drums at 123 bpm starting 0.3 s in; kick on 1 and 3 (louder on 1), snare on 2 and 4
    rng = np.random.default_rng(1)
    bpm, start, dur = 123, 0.3, 20.0
    x = rng.normal(0, 0.003, int(sr * dur))
    tt = np.arange(4000) / sr
    thump = np.sin(2 * np.pi * 60 * tt) * np.exp(-tt * 30)
    crack = rng.normal(0, 1, 4000) * np.exp(-tt * 60)
    true_beats = np.arange(start, dur - 0.2, 60 / bpm)
    for j, b in enumerate(true_beats):
        i = int(b * sr)
        if j % 2 == 0: x[i:i + 4000] += thump * (1.0 if j % 4 == 0 else 0.6)
        else: x[i:i + 4000] += crack * 0.4
    kick_env = rms_env(band(x, sr, hi=150), sr, smooth=1.0)
    got_bpm, beats, bars = beat_grid(novelty(x, sr), np.maximum(np.diff(kick_env, prepend=0), 0), dur)
    assert abs(got_bpm - bpm) < 0.5, got_bpm
    err = np.abs(beats[: len(true_beats)] - true_beats[: len(beats)]).max()
    assert err < 0.03, (err, beats[:4], true_beats[:4])
    assert abs(bars[0] - start) < 0.03, bars[:3]
    print(f"beats ok: {got_bpm:.2f} bpm, max error {err * 1000:.0f} ms, first bar {bars[0]:.3f}s")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main(sys.argv[1])
