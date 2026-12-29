"""
tests/test_mix_warnings.py: the program says when a pair will mix poorly.

The first tests hand over bar times written by hand; the last one lets the real
beat tracker hear made up songs. No recording is used here, so nothing below
says how often a warning is right on real music.
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.core.dj_analysis import SongStructure, analyze_structure, mix_warnings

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
