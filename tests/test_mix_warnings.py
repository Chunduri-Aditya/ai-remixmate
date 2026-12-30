"""
tests/test_mix_warnings.py: the program says when a pair will mix poorly.

The first tests hand over bar times written by hand; the last one lets the real
beat tracker hear made up songs. No recording is used here, so nothing below
says how often a warning is right on real music.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.core.dj_analysis import (
    SongStructure,
    analyze_structure,
    beat_warnings,
    mix_warnings,
    speed_warnings,
)

SR = 44100
NAMES = ("First", "Second")


def _song(starts) -> SongStructure:
    starts = [float(t) for t in starts]
    return SongStructure(bpm=120.0, duration=starts[-1] + 2.0 if starts else 0.0,
                         bars=[(t, t + 2.0) for t in starts])


STEADY = _song(np.arange(48) * 2.0)
SLOWING = _song(np.cumsum(np.linspace(1.9, 2.1, 48)))


def test_a_good_pair_gets_no_warning():
    assert mix_warnings(NAMES, (STEADY, STEADY), harmonic_score=0.8, tempo_ratio=0.952) == []


def test_clashing_keys_are_named():
    (text,) = mix_warnings(NAMES, (STEADY, STEADY), harmonic_score=0.2, tempo_ratio=1.0)
    assert "keys" in text and "clash" in text
    # -1 means the keys are not known, and that is no evidence of a clash
    assert mix_warnings(NAMES, (STEADY, STEADY), harmonic_score=-1.0, tempo_ratio=1.0) == []


@pytest.mark.parametrize("ratio, warned", [(0.93, False), (1.07, False), (0.90, True), (1.10, True)])
def test_a_big_tempo_change_is_named(ratio, warned):
    texts = mix_warnings(NAMES, (STEADY, STEADY), harmonic_score=1.0, tempo_ratio=ratio)
    assert len(texts) == warned
    if warned:
        assert "Second" in texts[0] and f"{ratio * 100:.0f} percent" in texts[0]


def test_an_unsteady_song_is_named():
    (text,) = mix_warnings(NAMES, (STEADY, SLOWING), harmonic_score=1.0, tempo_ratio=1.0)
    assert "Second" in text and "not steady" in text
    (text,) = mix_warnings(NAMES, (SLOWING, STEADY), harmonic_score=1.0, tempo_ratio=1.0)
    assert "First" in text


def test_a_slip_of_the_beat_tracker_is_not_a_drift():
    """When a melody joins an off beat bass, the tracker can move half a beat, onto
    the off beat, and back later. The song itself is steady: both demo songs do this."""
    slipped = np.arange(48) * 2.0
    slipped[17:38] -= 0.23
    assert mix_warnings(NAMES, (_song(slipped), STEADY), 1.0, 1.0) == []


def test_a_few_ms_of_tracking_error_are_not_a_drift():
    wobble = np.random.default_rng(0).uniform(-0.04, 0.04, 48)
    assert mix_warnings(NAMES, (_song(np.arange(48) * 2.0 + wobble), STEADY), 1.0, 1.0) == []
    assert mix_warnings(NAMES, (_song([]), _song([0.0, 5.0])), 1.0, 1.0) == []      # too short to tell


def _drums(bpm_from: float, bpm_to: float, beats: int = 184) -> np.ndarray:
    """A click on every beat over a quiet chord, at a tempo that moves in a straight line."""
    at = np.concatenate([[0.0], np.cumsum(60.0 / np.linspace(bpm_from, bpm_to, beats))])
    t = np.arange(int((at[-1] + 1.0) * SR)) / SR
    out = 0.05 * sum(np.sin(2 * np.pi * hz * t) for hz in (220.0, 261.6, 329.6))
    n = int(0.03 * SR)
    click = np.random.default_rng(1).standard_normal(n) * np.exp(-np.arange(n) / (0.005 * SR))
    for k, start in enumerate(at):
        s = int(start * SR)
        out[s:s + n] += (0.35 if k % 4 == 0 else 0.22) * click
    return out.astype(np.float32)


@pytest.mark.dj_analysis
def test_the_beat_tracker_hears_a_tempo_that_climbs():
    from scripts.demo import SAMPLES, make_song

    steady, climbing = (analyze_structure(_drums(*tempi), SR) for tempi in ((120.0, 120.0), (116.0, 128.0)))
    sample = analyze_structure(sum(make_song(**SAMPLES["Sample A"]).values()), SR)
    assert mix_warnings(NAMES, (steady, sample), 1.0, 1.0) == []
    (text,) = mix_warnings(NAMES, (steady, climbing), 1.0, 1.0)
    assert "Second" in text and "not steady" in text


# ---------------------------------------------------------------------------
# Half a beat off: the drums of the two songs do not fall together
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def demo_songs():
    """The two songs of the demo: name, audio, true start of bar 1, seconds per beat."""
    from scripts.demo import SAMPLES, make_song

    return [(name, sum(make_song(**spec).values()), spec["lead_in"], 60.0 / spec["bpm"])
            for name, spec in SAMPLES.items()]


def _beat_warnings(songs, grid_off, stretch=(slice(None), slice(None))):
    """What is said when the bars of each song were heard `grid_off` beats from the
    truth, over the bars in `stretch`. Song A leaves at bar 40, song B enters at bar 8."""
    structures = []
    for (_, audio, one, beat), off, where in zip(songs, grid_off, stretch, strict=True):
        starts = one + np.arange(48) * 4 * beat
        starts[where] += off * beat
        structures.append(SongStructure(bpm=60.0 / beat, duration=len(audio) / SR,
                                        bars=[(t, t + 4 * beat) for t in starts]))
    a, b = structures
    plan = SimpleNamespace(exit_time_a=a.bars[40][0], entry_time_b=b.bars[8][0])
    return beat_warnings([s[0] for s in songs], structures, [s[1] for s in songs], plan, SR)


def test_drums_that_fall_together_get_no_warning(demo_songs):
    assert _beat_warnings(demo_songs, (0.0, 0.0)) == []
    assert _beat_warnings(demo_songs, (-0.06, 0.06)) == []       # what the beat tracker is off by on a good day


@pytest.mark.parametrize("grid_off", [(-0.5, 0.0), (0.0, -0.46), (0.0, 0.5), (0.25, 0.0)])
def test_drums_that_fall_apart_are_named(demo_songs, grid_off):
    (text,) = _beat_warnings(demo_songs, grid_off)
    assert "half a beat" in text and "Sample A" in text and "Sample B" in text


def test_a_slip_away_from_the_cue_does_not_matter(demo_songs):
    """Both demo songs slip somewhere, and the demo mix is on the beat all the same."""
    assert _beat_warnings(demo_songs, (-0.46, -0.46), (slice(17, 38), slice(19, None))) == []


def test_without_a_low_drum_the_bars_decide(demo_songs):
    """No drum to compare: bars that jump by half a beat somewhere are a reason to
    warn, steady bars are not, and neither is a jump by a whole beat."""
    names, _, ones, beats = zip(*demo_songs, strict=True)
    quiet = [(n, np.zeros(100 * SR, dtype=np.float32), one, beat) for n, one, beat in zip(names, ones, beats, strict=True)]
    assert _beat_warnings(quiet, (0.0, 0.0)) == []
    assert _beat_warnings(quiet, (1.0, 0.0), (slice(17, None), slice(None))) == []
    (text,) = _beat_warnings(quiet, (-0.46, 0.0), (slice(17, 38), slice(None)))
    assert "half a beat" in text


# ---------------------------------------------------------------------------
# A speed heard at two thirds of the true one
# ---------------------------------------------------------------------------

@pytest.mark.dj_analysis
def test_a_fast_song_heard_too_slowly_is_named():
    from scripts.core.beat_synth import render_beat

    def said(true_bpm, genre, heard_bpm):
        drums = render_beat(true_bpm, genre=genre, bars=24, sr=SR, intensity=1.0, build_up=False)
        good = render_beat(120.0, genre="house", bars=24, sr=SR, intensity=1.0, build_up=False)
        return speed_warnings(NAMES, (SongStructure(bpm=120.0, duration=48.0), SongStructure(bpm=heard_bpm, duration=40.0)),
                              (good, drums), SR)

    (text,) = said(174.0, "dnb", 116.0)
    assert "Second" in text and "174" in text and "116" in text
    for bpm, genre in ((174.0, "dnb"), (126.0, "house"), (140.0, "trap"), (92.0, "hiphop")):
        assert said(bpm, genre, bpm) == []
    silent = np.zeros(20 * SR, dtype=np.float32)
    assert speed_warnings(NAMES, (STEADY, STEADY), (silent, silent[: SR // 2]), SR) == []
