"""
scripts/benchmarks/beat_slip.py: how often do the two songs of a mix fall off the
beat of each other, and does the program say so?

    .venv/bin/python -m scripts.benchmarks.beat_slip silences
    .venv/bin/python -m scripts.benchmarks.beat_slip pairs --seed 2

Every song is computed here, so its true beat is known. No recording is used and
no file is written, so the counts say nothing about how often this happens with
real music.

`silences` keeps the two songs of the demo and changes one number, the silence
before song B's first beat. Each mix is rendered in memory and measured with the
demo's own beat check.

`pairs` draws songs from a seed and plans every pair whose speeds, as heard, are
at most 8 percent apart. Nothing is rendered: the two places where the plan lets
the songs meet are compared with the known beats and bars.

Both leave out the key detection, which takes most of the time and has no part in
where the beat lands when the overlap is 8 bars.
"""

from __future__ import annotations

import argparse
import logging
import warnings
from collections import Counter
from unittest.mock import patch

import numpy as np

from scripts import demo

SR = demo.SR
SILENCES = (1.10, 0.0, 0.25, 0.48, 0.75, 1.0, 1.25, 1.5, 1.75)      # the first is the demo's own
CHORDS = ((0, 8, 5, 7), (0, 5, 8, 7), (0, 3, 5, 7), (0, 7, 8, 5))


def analyse(audio: np.ndarray):
    """The app's own analysis with a fixed answer for the key."""
    from scripts.core import key_detection
    from scripts.core.dj_engine import _analyze_impl

    key = key_detection.KeyResult("A", "minor", "8A", 0.9, {}, [1 / 12] * 12)
    with patch.object(key_detection, "detect_key", return_value=key), \
            patch.object(key_detection, "detect_key_segments", return_value=[]):
        return _analyze_impl(audio, SR)


def plan_pair(audios, structures):
    """The plan of the app for whole songs: the planner, then the choice of the entry."""
    from scripts.core.dj_engine import plan_transition
    from scripts.core.spectral_matching import apply_spectral_matching

    plan = plan_transition(*structures, transition_bars=8)
    apply_spectral_matching(plan, *audios, structures[1], SR)
    return plan


# ---------------------------------------------------------------------------
# One number of the demo changed
# ---------------------------------------------------------------------------

def one_silence(audio_a: np.ndarray, struct_a, silence: float) -> dict:
    """Mix the demo's songs with `silence` seconds before song B's first beat."""
    from scripts.core.dj_analysis import beat_warnings
    from scripts.core.dj_engine import DJEngine

    a, b = (demo.SAMPLES[name] for name in ("Sample A", "Sample B"))
    audio_b = sum(demo.make_song(**{**b, "lead_in": silence}).values())
    audios, structures = (audio_a, audio_b), (struct_a, analyse(audio_b))
    plan = plan_pair(audios, structures)
    mix = DJEngine(sr=SR).render(*audios, plan, full_output=True, transition_effect="none")
    bar = 240.0 / a["bpm"]
    start = a["lead_in"] + round((plan.exit_time_a - a["lead_in"]) / bar) * bar
    alone = range(plan.transition_bars * 4, (plan.transition_bars + 8) * 4)       # song B plays alone
    off = demo.beat_offsets(np.asarray(mix, dtype=np.float32), start, alone)
    return {"typical_ms": float(np.median(off)), "worst_ms": float(off.max()),
            "warnings": beat_warnings(("Sample A", "Sample B"), structures, audios, plan, SR)}


def silences() -> None:
    audio_a = sum(demo.make_song(**demo.SAMPLES["Sample A"]).values())
    struct_a = analyse(audio_a)
    print("silence before song B   drums off song A's beat, typical / worst   warned")
    for silence in SILENCES:
        got = one_silence(audio_a, struct_a, silence)
        print(f"  {silence:4.2f} s                {got['typical_ms']:4.0f} ms / {got['worst_ms']:4.0f} ms"
              f"                      {'yes' if got['warnings'] else 'no'}", flush=True)


# ---------------------------------------------------------------------------
# Pairs of drawn songs
# ---------------------------------------------------------------------------

def draw_songs(seed: int, count: int) -> list:
    """`count` song recipes. Some are there to provoke a false warning: a bass as deep
    as the kick drum off the beat, broken drum patterns, triplets, no drum at all."""
    rng = np.random.default_rng(seed)
    songs = []
    for _ in range(count):
        genre = str(rng.choice(["house", "techno", "hiphop", "trap", "dnb", "ambient", "triplets"],
                               p=[0.3, 0.2, 0.15, 0.05, 0.1, 0.1, 0.1]))
        slow, fast = {"hiphop": (84, 104), "trap": (130, 146), "dnb": (168, 178)}.get(genre, (112, 134))
        songs.append({
            "genre": genre, "bpm": round(float(rng.uniform(slow, fast)), 1),
            "root": int(rng.integers(50, 63)), "chords": CHORDS[int(rng.integers(4))],
            "lead_in": round(float(rng.uniform(0.0, 2.0)), 2), "pickup": int(rng.choice([0, 0, 0, 1, 2, 3])),
            "bass": str(rng.choice(["off the beat", "off the beat, deep", "on the beat", "on the beat, deep",
                                    "rolling", "none"], p=[0.3, 0.15, 0.15, 0.1, 0.15, 0.15])),
            "melody": (int(rng.integers(8, 25)), int(rng.integers(32, 49))),
            "drums": (int(rng.choice([0, 0, 8])), int(rng.choice([48, 48, 40]))),
        })
    return songs


def _drum_bar(bpm: float, genre: str) -> np.ndarray:
    from scripts.core import beat_synth

    if genre != "triplets":
        return beat_synth.render_beat(bpm, genre=genre, bars=1, sr=SR, intensity=1.0, build_up=False)
    beat = 60.0 / bpm
    out = np.zeros(int(4 * beat * SR), dtype=np.float32)
    hits = [(k, beat_synth._kick(SR), 0.9) for k in range(4)] + [(k, beat_synth._snare(SR), 0.7) for k in (1, 3)]
    hits += [(k / 3, beat_synth._hihat(SR), 0.5) for k in range(12)]
    for at, sound, gain in hits:
        s = int(at * beat * SR)
        out[s:s + len(sound)] += gain * sound[: len(out) - s]
    return out / np.abs(out).max()


def make_song(genre, bpm, root, chords, lead_in, pickup, bass, melody, drums) -> tuple:
    """A song of 48 bars after `pickup` beats of melody and drums. Returns the audio,
    the true start of bar 1 and the seconds per beat."""
    beat = 60.0 / bpm
    one = lead_in + pickup * beat
    out = np.zeros(int((one + demo.BARS * 4 * beat + 1.0) * SR), dtype=np.float32)

    def add(at: float, sound: np.ndarray, gain: float) -> None:
        s = int(round(at * SR))
        out[s:s + len(sound)] += gain * sound[: max(0, len(out) - s)]

    drum_bar, one_beat = _drum_bar(bpm, genre), int(beat * SR)
    for k in range(pickup):
        add(lead_in + k * beat, demo._tone(root + 12 + 2 * k, beat, 6, 0.005, 0.22), 0.20)
        add(lead_in + k * beat, drum_bar[(4 - pickup + k) * one_beat:(5 - pickup + k) * one_beat], 0.45)
    places = {"off": (0.5,), "on ": (0.0,), "rol": (0.25, 0.5, 0.75), "non": ()}[bass[:3]]
    for bar in range(demo.BARS):
        start = one + bar * 4 * beat
        step = chords[bar // 2 % 4]
        chord, third = root + step, 3 if step in (0, 5, 7) else 4
        if drums[0] <= bar < drums[1]:
            add(start, drum_bar, 0.45)
        for note in (0, third, 7):
            add(start, demo._tone(chord + note, 4 * beat, 5, 0.03, 3.0), 0.06)
        if bar >= 8:
            note = demo._tone(chord - (24 if "deep" in bass else 12), (0.24 if len(places) > 1 else 0.45) * beat,
                              4, 0.005, 0.4)
            for k in range(4):
                for place in places:
                    add(start + (k + place) * beat, note, 0.22)
        if melody[0] <= bar < melody[1]:
            for k, note in enumerate((12, 12 + third, 19, 12 + third, 24, 19, 12 + third, 19)):
                add(start + k * beat / 2, demo._tone(chord + note, beat, 6, 0.005, 0.22), 0.10)
    return out, one, beat


def _signed(beats: float, period: float) -> float:
    return (beats + period / 2) % period - period / 2


def heard_octave(heard: float, true: float) -> float:
    """1, 0.5 or 2 when the speed was heard right, at half or at double, which mix
    just as well; 0 when it was heard wrong."""
    return next((q for q in (1.0, 0.5, 2.0) if abs(heard / true / q - 1.0) <= 0.01), 0.0)


def pairs(seed: int, count: int) -> None:
    from scripts.core.dj_analysis import beat_warnings, speed_warnings

    songs = []
    for i, recipe in enumerate(draw_songs(seed, count)):
        audio, one, beat = make_song(**recipe)
        heard = analyse(audio)
        octave = heard_octave(heard.bpm, recipe["bpm"])
        songs.append({**recipe, "name": f"song {i + 1}", "audio": audio, "one": one, "beat": beat / (octave or 1.0),
                      "heard": heard, "right": bool(octave),
                      "warned": bool(speed_warnings([f"song {i + 1}"], [heard], [audio], SR))})
    print(f"{count} songs drawn from seed {seed}                                         songs   warned")
    for right, label in ((True, "speed heard right, or at half or double"), (False, "speed heard wrong")):
        group = [s for s in songs if s["right"] == right]
        print(f"  {label:<62} {len(group):5d} {sum(s['warned'] for s in group):5d}")
    for s in songs:
        if not s["right"]:
            print(f"    {s['genre']}, {s['bpm']} beats per minute, heard as {s['heard'].bpm:.1f}")

    all_pairs, warned, bar_pairs, bar_on_bar = Counter(), Counter(), Counter(), Counter()
    for a in songs:
        for b in songs:
            if a is b or abs(a["heard"].bpm / b["heard"].bpm - 1.0) > 0.08:
                continue
            audios, structures = (a["audio"], b["audio"]), (a["heard"], b["heard"])
            plan = plan_pair(audios, structures)
            said = bool(beat_warnings((a["name"], b["name"]), structures, audios, plan, SR))
            apart = ((plan.entry_time_b - b["one"]) / b["beat"]) - ((plan.exit_time_a - a["one"]) / a["beat"])
            off = abs(_signed(apart, 1.0))
            if not (a["right"] and b["right"]):
                case = "the speed of a song was heard wrong"
                said = said or a["warned"] or b["warned"]
            else:
                case = ("on the beat (0.1 beat or less apart)" if off <= 0.1 else
                        "between (0.1 to 0.25 beat apart)" if off <= 0.25 else
                        "about half a beat apart (more than 0.25)")
                start = "a pickup in one or both" if a["pickup"] or b["pickup"] else "no pickup"
                bar_pairs[start] += 1
                bar_on_bar[start] += abs(_signed(apart, 4.0)) <= 0.1
            all_pairs[case] += 1
            warned[case] += said
    print(f"\n{f'{sum(all_pairs.values())} pairs with speeds at most 8 percent apart':<64} pairs   warned")
    for case, n in sorted(all_pairs.items(), key=lambda kv: ("on the", "betwee", "about ", "the sp").index(kv[0][:6])):
        print(f"  {case:<62} {n:5d} {warned[case]:5d}")
    print("\nSpeeds heard right: is bar 1 of one song on bar 1 of the other?   pairs   yes")
    for start in ("no pickup", "a pickup in one or both"):
        print(f"  {start:<62} {bar_pairs[start]:5d} {bar_on_bar[start]:5d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("what", choices=("silences", "pairs"))
    ap.add_argument("--seed", type=int, default=2, help="which songs `pairs` draws (default 2)")
    ap.add_argument("--songs", type=int, default=40, help="how many songs `pairs` draws (default 40)")
    args = ap.parse_args()
    demo.use_folder(demo.ROOT / "runs" / "beat_slip")       # only read: the app's own stores stay out of it
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    if args.what == "silences":
        silences()
    else:
        pairs(args.seed, args.songs)


if __name__ == "__main__":
    main()
