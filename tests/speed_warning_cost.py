"""
tests/speed_warning_cost.py: how often is a song named for its speed although the
speed was heard right? Not a test: pytest does not collect it.

    .venv/bin/python -m tests.speed_warning_cost --seed 5

Every song runs in triplets, because there the drums come closest to a repeat after
2 2/3 beats, which is what the warning looks for. The songs differ in what can
provoke it: how loud the hi-hat is and how many kick drums a bar has. They are
computed in memory and no file is written. The counts are not rates: other songs
would give other numbers.
"""

from __future__ import annotations

import argparse
import logging
import warnings
from collections import Counter
from unittest.mock import patch

import numpy as np

from scripts import demo
from scripts.benchmarks import beat_slip

SR = demo.SR
KICKS = {"4 kicks a bar": (0, 1, 2, 3), "2 kicks a bar": (0, 2), "no kick": ()}


def drum_bar(bpm: float, kicks: tuple, hat: float) -> np.ndarray:
    from scripts.core import beat_synth

    beat = 60.0 / bpm
    out = np.zeros(int(4 * beat * SR), dtype=np.float32)
    hits = [(k, beat_synth._kick(SR), 0.9) for k in kicks] + [(k, beat_synth._snare(SR), 0.7) for k in (1, 3)]
    hits += [(k / 3, beat_synth._hihat(SR), hat) for k in range(12)]
    for at, sound, gain in hits:
        s = int(at * beat * SR)
        out[s:s + len(sound)] += gain * sound[: len(out) - s]
    return out / np.abs(out).max()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--songs", type=int, default=40)
    args = ap.parse_args()
    demo.use_folder(demo.ROOT / "runs" / "beat_slip")       # only read: the app's own stores stay out of it
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    from scripts.core.dj_analysis import speed_warnings

    rng = np.random.default_rng(args.seed)
    songs, named = Counter(), Counter()
    for _ in range(args.songs):
        kicks = str(rng.choice(list(KICKS)))
        hat = round(float(rng.uniform(0.3, 1.2)), 2)
        recipe = {"genre": "triplets", "bpm": round(float(rng.uniform(84, 134)), 1), "root": int(rng.integers(50, 63)),
                  "chords": beat_slip.CHORDS[int(rng.integers(4))], "lead_in": round(float(rng.uniform(0.0, 2.0)), 2),
                  "pickup": 0, "bass": str(rng.choice(["off the beat", "on the beat", "rolling", "none"])),
                  "melody": (16, 40), "drums": (0, 48)}
        with patch.object(beat_slip, "_drum_bar", lambda bpm, genre, kicks=kicks, hat=hat: drum_bar(bpm, KICKS[kicks], hat)):
            audio, _, _ = beat_slip.make_song(**recipe)
        heard = beat_slip.analyse(audio)
        case = (kicks, "heard right" if beat_slip.heard_octave(heard.bpm, recipe["bpm"]) else "heard wrong")
        said = bool(speed_warnings(["song"], [heard], [audio], SR))
        songs[case] += 1
        named[case] += said
        if said:
            print(f"  named: {recipe['bpm']} beats per minute, heard as {heard.bpm:.1f}, {kicks}, hi-hat {hat}, "
                  f"bass {recipe['bass']}", flush=True)
    print(f"\n{args.songs} songs in triplets drawn from seed {args.seed}           songs   named")
    for speed in ("heard right", "heard wrong"):
        for kicks in KICKS:
            print(f"  speed {speed}, {kicks:<34} {songs[kicks, speed]:5d} {named[kicks, speed]:5d}")
    right = [(songs[k, "heard right"], named[k, "heard right"]) for k in KICKS]
    print(f"  {'all whose speed was heard right':<54} {sum(n for n, _ in right):5d} {sum(n for _, n in right):5d}")


if __name__ == "__main__":
    main()
