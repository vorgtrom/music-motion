# music motion

Turn any song into a beat-reactive motion video. About 32,000 dots follow the drums, vocals and keys,
right in your browser, and export as an mp4 with sound.

<p align="center">
  <img src="docs/demo.webp" width="540" alt="Gold dots on a dark background forming a ring, spiral, fan, tower, burst, crown and string in time with a song">
</p>

`analyze.py` splits the track into stems with [Demucs](https://github.com/adefossez/demucs) and finds the beats.
`index.html` draws the motion and exports the video. Everything runs on your own computer; your song is never uploaded.

## The seven shapes

![Ring, spiral, fan, tower, burst, crown, string, and a string breaking apart on a beat](docs/shapes.jpg)

Ring, Spiral, Fan, Tower, Burst, Crown and String. The last picture is String breaking apart on a beat.
Each shape gets a roughly equal share of the song, and changes land on bar lines.

## What you need

- [Python 3](https://www.python.org/downloads/)
- [ffmpeg](https://ffmpeg.org) on your PATH (Windows: `winget install Gyan.FFmpeg`, then reopen the terminal)
- Chrome or Edge
- An internet connection for setup and for opening the page, which loads three.js from a CDN

A graphics card isn't required. Demucs uses an NVIDIA card if PyTorch can see one, otherwise the processor, which is slower.

## Setup (once)

```powershell
git clone https://github.com/vorgtrom/music-motion.git
cd music-motion
python -m venv .venv
.venv\Scripts\python -m pip install demucs torch torchaudio numpy scipy
```

On macOS or Linux, use `.venv/bin/python` wherever you see `.venv\Scripts\python`. Only Windows has been tested.

## Make a video

1. Put your mp3 in this folder. Songs aren't included in the repo.
2. Analyze it. The first run also downloads the Demucs model.

   ```powershell
   .venv\Scripts\python analyze.py song.mp3
   ```

3. Start the page and leave this running:

   ```powershell
   .venv\Scripts\python -m http.server 8731
   ```

4. Open http://localhost:8731 in Chrome or Edge and click to play.
5. Click **↓ export video**, choose where to save it, and wait for "saved ✓".

For another song, repeat step 2 with the new file and refresh the page. `analysis.json` holds one song at a time.

![The player in a browser window, with the export button at the top and the song's lanes along the bottom](docs/player.png)

| Control | What it does |
|---|---|
| Click the picture, or Space | Play and pause |
| Click the lanes | Jump to that part of the song |
| ↓ export video | Save the whole song as a 1080×1350, 24 fps mp4 |

Exports are large because the dots are so detailed: a 4:18 song came out at 486 MB.

## What drives what

| Sound | Motion |
|---|---|
| Hi-hats | Camera orbit |
| Energy | Camera height |
| Vocal | Lift |
| Keys | Rotation |
| Kick | Breath: dots push outward and light runs along the lines |
| Snare | Flip |
| Beat | Clock |

The outer circle charts the loudness of the last 8 beats.

## Choose your own shape changes

Edit `sections` in `analysis.json`, then refresh the page. `t` is the start time in seconds,
and each change moves to the bar line within two bars of it where the loudness changes most:

```json
"sections": [
  { "t": 0, "shape": "ring" },
  { "t": 32.5, "shape": "burst" },
  { "t": 64, "shape": "crown" }
]
```

Shapes: `ring`, `spiral`, `fan`, `tower`, `burst`, `crown`, `string`. Analyzing a song again overwrites your edits.

## If something goes wrong

- **Blank page:** open it through http://localhost:8731, not by double-clicking `index.html`, and make sure `analysis.json` exists.
- **No sound or picture after analyzing:** the mp3 has to be in the same folder as `index.html`.
- **"This browser can't export video":** use Chrome or Edge.
- **Shape changes feel off the beat:** beat detection assumes a steady tempo in 4/4, so songs that speed up or change metre drift.

To check onset and beat detection on synthetic drums:

```powershell
.venv\Scripts\python analyze.py selftest
```

## Credits

Inspired by [Phi Hoang's music-driven motion pieces](https://x.com/apostraphi/status/2109653679184003081).
Built with [Demucs](https://github.com/adefossez/demucs), [three.js](https://threejs.org) and
[mp4-muxer](https://github.com/Vanilagy/mp4-muxer).

## License

[MIT](LICENSE)
