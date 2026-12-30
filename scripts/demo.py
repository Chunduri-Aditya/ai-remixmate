"""
scripts/demo.py: mix two songs with the real engine and check the result.

    ./scripts/demo.sh                       # two sample songs, made on the spot
    ./scripts/demo.sh first.mp3 second.mp3  # two songs of your own
    ./scripts/demo.sh --split first.mp3 second.mp3  # the same, split into stems first
    ./scripts/demo.sh --silence 0.48        # the sample songs, another silence before song B

The sample songs are computed here with numpy, so there is nothing to download
and nothing to license. Because the demo builds them, it knows their true tempo,
key and beat times, and can check the finished mix against the truth. The mix
itself is rendered by task_dj_remix, the function behind POST /dj-remix.

One run proves one case. The silence before each song is fixed, and with another
one the beat can be heard wrong and the check fails: try --silence. Nine of them in
one table: .venv/bin/python -m scripts.benchmarks.beat_slip silences

Everything is written to runs/demo (ignored by git), or to the folder given with
--out. The library, outputs and data folders of the app are not touched.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SR = 44100
SAMPLES = {
    # tempo, seconds of silence before the first beat, home note (MIDI), chord roots
    "Sample A": {"bpm": 120.0, "lead_in": 0.35, "root": 57, "chords": (0, 8, 5, 7), "key": "A minor"},
    "Sample B": {"bpm": 126.0, "lead_in": 1.10, "root": 59, "chords": (0, 5, 8, 7), "key": "B minor"},
}
BARS = 48


def use_folder(out: Path) -> None:
    """Point every store of the app at `out`. scripts.core.paths freezes these at
    import, so no scripts module is imported before this runs."""
    for name in ("DATABASE_URL", "REMIXMATE_LIBRARY_DIR", "REMIXMATE_OUTPUTS_DIR", "REMIXMATE_AUTH_ENABLED"):
        os.environ.pop(name, None)
    os.environ.update({
        "REMIXMATE_LIBRARY_LIBRARY_DIR": str(out / "library"),
        "REMIXMATE_LIBRARY_OUTPUTS_DIR": str(out / "outputs"),
        "REMIXMATE_DATA_DIR": str(out / "data"),
        "REMIXMATE_METADATA_CACHE_PATH": str(out / "data" / "metadata.db"),
        "REMIXMATE_DATABASE_PATH": str(out / "data" / "remixmate.db"),
        "REMIXMATE_DATABASE_EMBEDDINGS_PATH": str(out / "data" / "song_embeddings.json"),
    })


# ---------------------------------------------------------------------------
# Sample songs
# ---------------------------------------------------------------------------

def _tone(midi: float, seconds: float, partials: int, attack: float, decay: float) -> np.ndarray:
    """One note: a stack of partials with a short attack and an exponential decay."""
    t = np.arange(int(seconds * SR)) / SR
    hz = 440.0 * 2.0 ** ((midi - 69) / 12.0)
    wave = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, partials + 1))
    return (wave * np.minimum(1.0, t / attack) * np.exp(-t / decay)).astype(np.float32)


def make_song(bpm: float, lead_in: float, root: int, chords: tuple, **_) -> dict:
    """The four stems of a song of BARS bars. Drums throughout, bass from bar 8,
    melody from bar 16 to bar 40."""
    from scripts.core.beat_synth import render_beat

    beat = 60.0 / bpm
    n = int((lead_in + BARS * 4 * beat + 1.0) * SR)
    stems = {name: np.zeros(n, dtype=np.float32) for name in ("vocals", "drums", "bass", "other")}

    def add(stem: str, at: float, sound: np.ndarray, gain: float) -> None:
        s = int(round(at * SR))
        stems[stem][s:s + len(sound)] += gain * sound[: max(0, n - s)]

    drum_bar = render_beat(bpm, genre="house", bars=1, sr=SR, intensity=1.0, build_up=False)
    for bar in range(BARS):
        start = lead_in + bar * 4 * beat
        chord = root + chords[bar // 2 % 4]
        third = 3 if chords[bar // 2 % 4] in (0, 5, 7) else 4      # minor i, iv, v; major VI
        add("drums", start, drum_bar, 0.45)
        for note in (0, third, 7):
            add("other", start, _tone(chord + note, 4 * beat, 5, 0.03, 3.0), 0.06)
        if bar >= 8:
            for k in range(4):
                add("bass", start + (k + 0.5) * beat, _tone(chord - 12, 0.45 * beat, 4, 0.005, 0.4), 0.22)
        if 16 <= bar < 40:
            for k, note in enumerate((12, 12 + third, 19, 12 + third, 24, 19, 12 + third, 19)):
                add("vocals", start + k * beat / 2, _tone(chord + note, beat, 6, 0.005, 0.22), 0.10)
    return stems


def add_to_library(name: str, stems: dict) -> None:
    from scripts.core.paths import song_dir

    folder = song_dir(name)
    folder.mkdir(parents=True, exist_ok=True)
    for stem, audio in stems.items():
        sf.write(str(folder / f"{stem}.wav"), audio, SR, subtype="PCM_16")
    sf.write(str(folder / "full.wav"), sum(stems.values()), SR, subtype="PCM_16")


def add_own_song(path: Path, split: bool) -> str:
    """Copy one of the user's files into the demo library, as mono 44.1 kHz WAV.
    With `split`, Demucs also separates it into voice, drums, bass and the rest.

    The folder is named after the file and its content, so two files called
    song.wav stay two songs and an edited file does not meet its old stems. A
    split song has its own folder, so a run without `split` never finds stems."""
    from scripts.core.audio_source import decode_song_file
    from scripts.core.paths import sanitize_song_name, song_dir

    audio = decode_song_file(path, SR)
    name = (f"{sanitize_song_name(path.stem)[:90] or 'song'}-"
            f"{hashlib.sha256(path.read_bytes()).hexdigest()[:8]}{'-split' if split else ''}")
    song_dir(name).mkdir(parents=True, exist_ok=True)
    sf.write(str(song_dir(name) / "full.wav"), audio, SR, subtype="PCM_16")
    if split:
        from scripts.core.stems import separate_song_stems

        print(f"Splitting {path.name} into voice, drums, bass and the rest. This takes a few minutes.", flush=True)
        result = separate_song_stems(name, enhance=False)
        if not result.success:
            raise SystemExit(f"Could not split {path.name}: {result.error}")
    return name


# ---------------------------------------------------------------------------
# Mix and check
# ---------------------------------------------------------------------------

def render(song_a: str, song_b: str, bars: int) -> dict:
    from scripts.api import jobs
    from scripts.api.schemas import JobType
    from scripts.api.task_modules.remix import task_dj_remix

    job = jobs.create_job(JobType.DJ_REMIX, {"song_a": song_a, "song_b": song_b})
    return task_dj_remix(job, song_a, song_b, transition_bars=bars)


def plain_fade(start: float, seconds: float) -> np.ndarray:
    """What a music player does: fade A out and B in, with no other change."""
    from scripts.core.audio_source import load_source_audio

    (a, _), (b, _) = load_source_audio("Sample A", sr=SR), load_source_audio("Sample B", sr=SR)
    s, n = int(start * SR), int(seconds * SR)
    t = np.linspace(0.0, np.pi / 2, n, dtype=np.float32)
    return np.concatenate([a[:s], a[s:s + n] * np.cos(t) + b[:n] * np.sin(t), b[n:]])


def _kick_level(audio: np.ndarray) -> np.ndarray:
    """Loudness below 75 Hz once per millisecond. Only the kick drum is that low."""
    from scipy.signal import butter, sosfiltfilt

    low = sosfiltfilt(butter(4, 75, "low", fs=SR, output="sos"), audio)
    return np.sqrt(np.convolve(low ** 2, np.ones(SR // 50) / (SR // 50), "same"))[::SR // 1000]


def beat_offsets(mix: np.ndarray, start: float, beats: range) -> np.ndarray:
    """Keep tapping song A's beat through the mix. For each beat counted from
    `start`, how many ms away is the kick drum that is really playing?

    One bar of kicks is slid over the mix, half a beat either way, to the place
    where it fits best. 0 is on the beat and 250 is right between two beats.
    """
    from scripts.core.beat_synth import render_beat

    beat = 60.0 / SAMPLES["Sample A"]["bpm"]
    per_s = SR / (SR // 1000)
    bar = int(4 * beat * per_s)
    drums = render_beat(60.0 / beat, genre="house", bars=3, sr=SR, intensity=0.45, build_up=False)
    kicks = _kick_level(drums)[bar: 2 * bar]
    kicks = kicks - kicks.mean()
    level, half, out = _kick_level(mix), int(beat * per_s / 2), []
    for k in beats:
        at = int(round((start + k * beat) * per_s))
        fits = []
        for shift in range(-half, half):
            window = level[at + shift: at + shift + bar]
            window = window - window.mean()
            fits.append(float(window @ kicks) / (float(np.linalg.norm(window)) + 1e-9))
        out.append((int(np.argmax(fits)) - half) * 1000.0 / per_s)
    return np.abs(np.asarray(out))


# ---------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------

_STYLE = """<style>
  text { font: 14px system-ui, sans-serif; fill: #666666 } .ink { fill: #191919 }
  .main { fill: #257de0; stroke: #257de0 } .rest { fill: #9a9a9a; stroke: #9a9a9a }
  .grid { stroke: #e4e4e4 } .band { fill: #257de0; opacity: .1 } polyline { fill: none !important; stroke-width: 2 }
  @media (prefers-color-scheme: dark) { text { fill: #9c9c9c } .ink { fill: #efefef }
    .main { fill: #338ced; stroke: #338ced } .rest { fill: #7d7d7d; stroke: #7d7d7d }
    .grid { stroke: #383838 } .band { fill: #338ced; opacity: .16 } }
</style>"""


def draw_mix(path: Path, mix: np.ndarray, start: float, end: float) -> None:
    """The finished mix as a waveform, with the overlap in the accent colour."""
    n, w = 135, 540
    step = len(mix) // n
    peaks = np.array([np.sqrt(np.mean(mix[i * step:(i + 1) * step] ** 2)) for i in range(n)])
    peaks = peaks / peaks.max() * 46
    total = len(mix) / SR
    x0, x1 = start / total * w, end / total * w
    bars = "".join(
        f'<rect class="{"main" if x0 <= (i + .5) * 4 <= x1 else "rest"}" stroke="none" style="stroke:none" '
        f'x="{i * 4 + .5}" y="{78 - p:.1f}" width="3" height="{2 * p:.1f}" rx="1.5"/>' for i, p in enumerate(peaks))
    label = "".join(
        f'<text class="ink" x="{x:.0f}" y="16" text-anchor="middle">{t}</text>'
        for x, t in ((x0 / 2, "Song A alone"), ((x0 + x1) / 2, "both"), ((x1 + w) / 2, "Song B alone")))
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} 150" role="img" '
        f'aria-label="Waveform of the mix">{_STYLE}{label}{bars}'
        f'<text x="0" y="146">0:00</text><text x="{x0:.0f}" y="146" text-anchor="middle">{_clock(start)}</text>'
        f'<text x="{x1:.0f}" y="146" text-anchor="middle">{_clock(end)}</text>'
        f'<text x="{w}" y="146" text-anchor="end">{_clock(total)}</text></svg>\n', encoding="utf-8")


def draw_offsets(path: Path, ours: np.ndarray, plain: np.ndarray, beats: range, bars: int) -> None:
    """Distance from the beat, one point per beat, for the mix and the plain fade."""
    w, h, left, top = 540, 320, 40, 52
    x = {k: left + (k - beats[0]) / (len(beats) - 1) * (w - left - 12) for k in beats}
    right = x[bars * 4]

    def y(ms: float) -> float:
        return h - 44 - ms / 250.0 * (h - 44 - top)

    def line(values: np.ndarray, cls: str) -> str:
        points = " ".join(f"{x[k]:.1f},{y(v):.1f}" for k, v in zip(beats, values))
        return f'<polyline class="{cls}" stroke-linejoin="round" points="{points}"/>'

    grid = "".join(f'<line class="grid" x1="{left}" x2="{w - 12}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v}</text>' for v in range(0, 251, 50))
    ticks = "".join(f'<text x="{x[k]:.1f}" y="{h - 24}" text-anchor="middle">{k // 4}</text>'
                    for k in beats if k % 16 == 0)
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Distance from the '
        f'beat over time">{_STYLE}<rect class="band" x="{x[0]:.1f}" y="{top}" width="{right - x[0]:.1f}" '
        f'height="{y(0) - top:.1f}"/><text x="{(x[0] + right) / 2:.1f}" y="{top - 8}" text-anchor="middle">'
        f'both songs play</text>{grid}{ticks}{line(plain, "rest")}{line(ours, "main")}'
        f'<text x="{left}" y="{h - 6}">bars since song B started to come in</text>'
        f'<rect class="main" x="{left}" y="12" width="16" height="3"/><text class="ink" x="{left + 22}" y="18">'
        f'RemixMate</text><rect class="rest" x="{left + 110}" y="12" width="16" height="3"/>'
        f'<text class="ink" x="{left + 132}" y="18">plain fade</text>'
        f'<text x="{w - 12}" y="18" text-anchor="end">ms off the beat</text></svg>\n', encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def _describe(res: dict, titles: list) -> None:
    for side, title in zip("ab", titles, strict=True):
        print(f"  {title:<28.28} {res['bpm_' + side]:6.1f} beats per minute, "
              f"{res['key_' + side]} ({res['camelot_' + side]} on the DJ key wheel)")
    line = res["timeline"]
    print("\nThe plan it made")
    print(f"  Overlap      {_clock(line['overlap_start_s'])} to {_clock(line['overlap_end_s'])} "
          f"({res['transition_bars']} bars, {res['transition_sec']:.0f} s)")
    print(f"  Bass handover at {_clock(line['bass_swap_s'])}, so two basslines never play together"
          if res["stem_blend"] else "  Whole songs are blended: there are no separate instrument tracks for them")
    print(f"  Tempo        song B plays at {res['tempo_ratio'] * 100:.1f} percent of its speed")
    shift = res["pitch_shift"]
    print(f"  Key          song B is moved by {shift:+d} semitones" if shift else "  Key          left as it is")
    if res.get("warnings"):
        print("\nWorth knowing")
        for text in res["warnings"]:
            for name, title in zip((res["song_a"], res["song_b"]), titles, strict=True):
                text = text.replace(name, title)      # the user knows the file, not the folder
            print(f"  {text}")


def _check(res: dict, mix: np.ndarray, out: Path) -> bool:
    """Compare the finished file, and a plain fade of the same songs, with the truth."""
    from scripts.core.beat_tracker import get_configured_tracker
    from scripts.core.key_detection import detect_key
    from scripts.core.mastering import master_mix

    a = SAMPLES["Sample A"]
    bar = 240.0 / a["bpm"]
    start, seconds = res["timeline"]["overlap_start_s"], res["transition_sec"]
    # The true bar of song A nearest to where the overlap starts
    true_start = a["lead_in"] + round((start - a["lead_in"]) / bar) * bar
    plain, _ = master_mix(plain_fade(true_start, seconds), sr=SR, target_lufs=-14.0)
    sf.write(str(out / "plain_fade.wav"), plain, SR, subtype="PCM_16")

    # Up to 16 bars after the overlap, or as far as the song goes when it came in late
    last = min((res["transition_bars"] + 16) * 4, int((min(len(mix), len(plain)) / SR - true_start) * 4 / bar - 4.5))
    if last < (res["transition_bars"] + 2) * 4:
        print("\nSong B came in so late that too little of it is left to check. CHECKS FAILED")
        return False
    beats = range(-8, last + 1)
    rows = {}
    for name, audio in (("RemixMate", mix), ("plain fade", plain)):
        tail = audio[int((true_start + seconds + bar) * SR):]
        key = detect_key(tail, SR)
        off = beat_offsets(audio, true_start, beats)
        rows[name] = {"bpm": get_configured_tracker().track(tail, SR).bpm, "off": off, "worst": off[8:].max(), "typical": np.median(off[8:]),
                      "key": f"{key.key_name} {key.mode}"}
    ours, theirs = rows["RemixMate"], rows["plain fade"]
    draw_offsets(out / "beat_offset.svg", ours["off"], theirs["off"], beats, res["transition_bars"])

    print("\nChecks on the finished file            RemixMate       plain fade")
    print(f"  Overlap starts, against a true bar   {(start - true_start) * 1000:+.0f} ms")
    print(f"  Tempo once song B plays alone        {ours['bpm']:5.1f} BPM       {theirs['bpm']:5.1f} BPM")
    print(f"  Key once song B plays alone          {ours['key']:<15} {theirs['key']}")
    for label in ("typical", "worst"):            # from the start of the overlap to 16 bars after it
        print(f"  Drums off song A's beat, {label:<11} {f'{ours[label]:.0f} ms':<15} {theirs[label]:.0f} ms")
    print(f"  Loudness (target -14 LUFS)           {res['lufs']} LUFS")
    ok = (abs(start - true_start) < 0.04 and abs(ours["bpm"] - a["bpm"]) < 1.0 and ours["key"] == a["key"]
          and ours["worst"] < 40.0 and res["quality_passed"])
    print("  All checks passed" if ok else "  CHECKS FAILED")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="Mix two songs with the RemixMate engine.")
    ap.add_argument("songs", nargs="*", type=Path, help="two audio files (default: two sample songs)")
    ap.add_argument("--bars", type=int, default=8,
                    help="length of the overlap in bars, a multiple of 8 from 8 to 64 (default 8)")
    ap.add_argument("--split", action="store_true",
                    help="split your own songs into separate instruments first, so each one fades on its own "
                         "and the key can be matched (the first use downloads an 80 MB model)")
    ap.add_argument("--silence", type=float,
                    help="seconds of silence before the second sample song, 0 to 10 (default 1.1)")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "demo", help="output folder (default runs/demo)")
    args = ap.parse_args()
    if len(args.songs) not in (0, 2):
        ap.error("give two audio files, or none to use the sample songs")
    if args.bars not in range(8, 65, 8):
        ap.error(f"--bars must be a multiple of 8 from 8 to 64, not {args.bars}")
    if args.silence is not None:
        if args.songs:
            ap.error("--silence is for the two sample songs, not for your own")
        if not 0 <= args.silence <= 10:
            ap.error(f"--silence must be 0 to 10 seconds, not {args.silence}")
        SAMPLES["Sample B"]["lead_in"] = args.silence
    for song in args.songs:
        if not song.is_file():
            ap.error(f"no such file: {song}")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    use_folder(out)
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)

    if args.songs:
        try:
            names = [add_own_song(p, args.split) for p in args.songs]
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        titles = [p.name for p in args.songs]
        print()
    else:
        names = titles = list(SAMPLES)
        print("Two sample songs, made for this demo")
        for name, spec in SAMPLES.items():
            add_to_library(name, make_song(**spec))
            print(f"  {name:<28} {spec['bpm']:6.1f} beats per minute, {spec['key']}")
        print()

    began = time.time()
    try:
        res = render(*names, args.bars)
    except ValueError as exc:
        reason = str(exc)
        for name, song in zip(names, args.songs, strict=False):   # the user knows the file, not the folder
            reason = reason.replace(name, str(song))
        print(f"Could not mix these songs: {reason}", file=sys.stderr)
        return 2
    took = time.time() - began
    shutil.copyfile(res["output"], out / "mix.wav")
    mix, _ = sf.read(str(out / "mix.wav"), dtype="float32")
    print("What the engine heard")
    _describe(res, titles)
    draw_mix(out / "mix.svg", mix, res["timeline"]["overlap_start_s"], res["timeline"]["overlap_end_s"])
    ok = _check(res, mix, out) if not args.songs else True
    print(f"\nMix: {os.path.relpath(out / 'mix.wav')} ({_clock(len(mix) / SR)}, made in {took:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
