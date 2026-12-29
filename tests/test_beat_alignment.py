"""
tests/test_beat_alignment.py: song B's bars land on song A's bars.

Every song here is silence with one short click at the start of each bar, and
each song has its own lead in before bar 0, like a real file. The plan is
written by hand from those known bar times, so no beat tracker is involved and
a failure can only come from the renderer. The clicks of B are read back from
the part of the output where B plays alone, and must sit on A's bar grid
carried on past the exit point.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from scripts.core.dj_analysis import EQPlan, TransitionPlan
from scripts.core.dj_engine import DJEngine

SR = 44100          # the rate every app render uses
BPM_A = 120.0
TOLERANCE_MS = 15.0     # the phase vocoder smears a click by a few ms


def _bar(bpm: float) -> float:
    return 4 * 60.0 / bpm


def _bar_clicks(bpm: float, lead_in: float, bars: int) -> np.ndarray:
    """One 5 ms noise click per bar, the first one `lead_in` seconds in."""
    out = np.zeros(int((lead_in + bars * _bar(bpm)) * SR), dtype=np.float32)
    n = int(0.005 * SR)
    click = np.random.default_rng(0).choice([-0.8, 0.8], n).astype(np.float32)
    click *= np.exp(-np.arange(n, dtype=np.float32) / (0.001 * SR))     # peak on sample 0
    for k in range(bars):
        s = int(round((lead_in + k * _bar(bpm)) * SR))
        out[s:s + n] = click[: len(out[s:s + n])]
    return out


def _plan(bpm_b: float, lead_a: float, lead_b: float, exit_bar: int, entry_bar: int,
          bars: int) -> TransitionPlan:
    eq = EQPlan(hp_start_hz=400.0, hp_end_hz=80.0, hp_ramp_bars=bars // 2,
                bass_swap_bar=bars // 2, bass_crossover_hz=150.0,
                a_fade_start_bar=0, a_fade_end_bar=bars, b_fade_start_bar=0, b_fade_end_bar=bars)
    return TransitionPlan(
        exit_bar_a=exit_bar, exit_time_a=lead_a + exit_bar * _bar(BPM_A),
        entry_bar_b=entry_bar, entry_time_b=lead_b + entry_bar * _bar(bpm_b),
        transition_bars=bars, transition_seconds=bars * _bar(BPM_A),
        bpm_a=BPM_A, bpm_b=bpm_b, tempo_shift_ratio=BPM_A / bpm_b, eq=eq,
    )


def _errors_ms(out: np.ndarray, plan: TransitionPlan) -> np.ndarray:
    """Distance of each of B's clicks from A's bar grid, over 6 bars after the overlap."""
    bar = _bar(BPM_A)
    start = plan.exit_time_a + plan.transition_seconds
    errs = []
    for k in range(1, 7):
        lo = int((start + (k - 0.5) * bar) * SR)
        window = np.abs(out[lo: lo + int(bar * SR)])
        assert window.max() > 0.05, f"no click of song B in bar {k} after the overlap"
        errs.append((lo + int(np.argmax(window))) / SR - (start + k * bar))
    return np.asarray(errs) * 1000.0


# (bpm of B, lead in of A, lead in of B)
CASES = [
    pytest.param(120.0, 0.0, 0.0, id="same tempo, no lead in"),
    pytest.param(120.0, 0.35, 1.2, id="same tempo, different lead ins"),
    pytest.param(126.0, 0.35, 1.2, id="5 percent faster, different lead ins"),
    pytest.param(121.5, 0.35, 1.2, id="1.2 percent faster, different lead ins"),
    pytest.param(118.2, 0.1, 0.9, id="1.5 percent slower, different lead ins"),
]


@pytest.mark.parametrize("bpm_b, lead_a, lead_b", CASES)
@pytest.mark.parametrize("path", ["render", "stems", "chain"])
def test_bars_of_b_land_on_bars_of_a(path, bpm_b, lead_a, lead_b, tmp_path):
    a = _bar_clicks(BPM_A, lead_a, 32)
    b = _bar_clicks(bpm_b, lead_b, 60)
    plan = _plan(bpm_b, lead_a, lead_b, exit_bar=16, entry_bar=24, bars=16)
    engine = DJEngine(sr=SR)
    if path == "render":
        out = engine.render(a, b, plan, transition_effect="none")
    elif path == "chain":
        out = engine.render_chain([a, b], [plan], transition_effect="none")
    else:
        for name, audio in (("a", a), ("b", b)):
            (tmp_path / name).mkdir()
            sf.write(str(tmp_path / name / "drums.wav"), audio, SR)
        out = engine.render_stem_blend(a, b, plan, stems_dir_a=tmp_path / "a",
                                       stems_dir_b=tmp_path / "b", transition_effect="none")
    errs = _errors_ms(out, plan)
    assert np.abs(errs).max() <= TOLERANCE_MS, f"{path}: B is off A's bars by {np.round(errs, 1)} ms"


def test_entry_too_late_for_the_window_backs_up_by_whole_bars():
    """B has 20 bars and the plan enters at bar 12 with a 16 bar window: the
    entry has to move earlier, and it must still land on a bar of B."""
    a = _bar_clicks(BPM_A, 0.35, 32)
    b = _bar_clicks(BPM_A, 0.7, 20)
    b = np.concatenate([b, np.zeros(int(0.9 * SR), dtype=np.float32)])
    plan = _plan(BPM_A, 0.35, 0.7, exit_bar=16, entry_bar=12, bars=16)
    out = DJEngine(sr=SR).render(a, b, plan, transition_effect="none")
    # Read the second half of the overlap: A has clicks on the same bars there,
    # so mute A by giving the renderer a silent A of the same length.
    out_b = DJEngine(sr=SR).render(np.full_like(a, 1e-6), b, plan, transition_effect="none")
    assert len(out) == len(out_b)
    bar = _bar(BPM_A)
    for k in range(10, 16):
        lo = int((plan.exit_time_a + (k - 0.5) * bar) * SR)
        window = np.abs(out_b[lo: lo + int(bar * SR)])
        err_ms = ((lo + int(np.argmax(window))) / SR - (plan.exit_time_a + k * bar)) * 1000.0
        assert abs(err_ms) <= TOLERANCE_MS, f"bar {k}: {err_ms:.1f} ms off"
