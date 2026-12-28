# music motion

Turns a song into a beat-reactive motion video. `analyze.py` splits the track into stems with
Demucs and finds the beats; `index.html` draws ~32,000 dots that follow them, and exports an mp4.

Inspired by [Phi Hoang's music-driven motion pieces](https://x.com/apostraphi/status/2109653679184003081).

## Setup (once)

Needs Python and [ffmpeg](https://ffmpeg.org) on your PATH.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install demucs torch torchaudio numpy scipy
```

## Run a song

1. Put the mp3 in this folder. Songs aren't included in the repo.
2. Analyze it (this overwrites `analysis.json`):

   ```powershell
   .venv\Scripts\python analyze.py song.mp3
   ```

3. Start the page, then open http://localhost:8731 in Chrome or Edge:

   ```powershell
   python -m http.server 8731
   ```

Click the picture or press Space to play and pause. Click the lanes to seek.

**↓ export video** asks where to save, then writes a 1080×1350, 24 fps mp4 with sound.
Wait for "saved ✓".

## What drives what

| Sound | Motion |
|---|---|
| Hi-hats | camera orbit |
| Energy | camera height |
| Vocal | lift |
| Keys | rotation |
| Kick | breath |
| Snare | flip |
| Beat | clock |

The shape changes snap to bar lines. To choose your own, edit `sections` in `analysis.json`.

## Limits

- Beat detection assumes a steady tempo in 4/4.
- `python analyze.py selftest` checks onset and beat detection on synthetic drums.

## License

[MIT](LICENSE)
