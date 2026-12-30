"""
tests/test_mixing_fixes.py

One check per closed mixing item of the backlog (the MX ids in the git log).
The remix tasks run on a stub engine here, so these stay fast; the real renders
are in tests/test_render_e2e.py and tests/test_beat_alignment.py.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from pydantic import ValidationError  # noqa: E402

from scripts.api import jobs as job_store  # noqa: E402
from scripts.api.auth import DEFAULT_USER, current_user  # noqa: E402
from scripts.api.schemas import (  # noqa: E402
    BridgeBeatGenre,
    DJChainRequest,
    DJPreviewRequest,
    DJRemixRequest,
    JobType,
)
from scripts.api.task_modules import remix  # noqa: E402
from scripts.core import paths  # noqa: E402
from scripts.core.dj_analysis import Section, SongStructure, plan_transition  # noqa: E402

pytestmark = pytest.mark.integration

SR = 44100


def _structure(bpm: float = 120.0, n_bars: int = 64, key=("C", "major", "8B")) -> SongStructure:
    bar = 240.0 / bpm
    bars = [(i * bar, (i + 1) * bar) for i in range(n_bars)]
    total = n_bars * bar
    return SongStructure(
        bpm=bpm, duration=total, bars=bars,
        sections=[Section("intro", 0, 8, 0.0, 8 * bar, 0.3, 0.3),
                  Section("outro", n_bars - 16, n_bars, (n_bars - 16) * bar, total, 0.3, 0.3)],
        key_name=key[0], mode=key[1], camelot=key[2], key_confidence=0.9,
    )


class _StubEngine:
    """Records the steps a task asks for; `cancel_at` cancels the job there."""

    def __init__(self, job_id: str, cancel_at: str = "", used_stems: bool = True):
        self.job_id, self.cancel_at, self.steps = job_id, cancel_at, []
        self.used = used_stems
        self.master_input = None

    def _step(self, name: str) -> None:
        self.steps.append(name)
        if name == self.cancel_at:
            assert job_store.cancel_job(self.job_id) is True

    def as_mix_engine(self) -> remix.MixEngine:
        stub = self

        class DJEngine:
            def __init__(self, sr):
                self.sr = sr

            def render(self, a, b, plan, **kw):
                stub._step("render")
                stub.path = "whole songs"
                return np.full(self.sr * 8, 0.5, dtype=np.float32)

            def render_chain(self, tracks, plans, **kw):
                return self.render(None, None, None)

            def render_stem_blend(self, a, b, plan, **kw):
                self.used_stems = stub.used
                window = self.render(None, None, None)
                stub.path = "split instruments"
                return window

        def analyze(audio, sr):
            stub._step("analyze")
            return _structure()

        def plan(a, b, **kw):
            stub._step("plan")
            return plan_transition(a, b, **kw)

        def master(mix, sr, target_lufs):
            stub._step("master")
            stub.master_input = mix
            return mix, SimpleNamespace(lufs_integrated=-14.0, peak_dbfs=-1.0,
                                        dynamic_range_db=8.0, passed=True, notes=[])

        return remix.MixEngine(analyze, plan, DJEngine, master, -14.0, "current")


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run a remix task on the stub engine; returns (result, stub, new output folders)."""
    from scripts.core import music_intelligence, spectral_matching, spectral_sync

    def _no_vector(*a, **k):   # the transition score is optional; silence has none
        raise RuntimeError("no features in a stub render")

    current_user.set(DEFAULT_USER)
    monkeypatch.setattr(remix, "user_outputs_dir", lambda: tmp_path / "out")
    monkeypatch.setattr(remix, "_sweep_user_mixes", lambda: None)
    monkeypatch.setattr(remix, "song_dir", lambda name: tmp_path / "library" / name)
    monkeypatch.setattr(remix, "load_source_audio",
                        lambda name, sr=None, **kw: (np.zeros(SR, dtype=np.float32), sr or SR))
    monkeypatch.setattr(spectral_matching, "apply_spectral_matching", lambda *a, **k: None)
    monkeypatch.setattr(music_intelligence, "compute_track_vector", _no_vector)
    monkeypatch.setattr(spectral_sync, "apply_spectral_sync", lambda mix, sr, plan, **k: (mix, None))

    def _run(task, *args, cancel_at="", used_stems=True, **kw):
        job_id = job_store.create_job(JobType.DJ_REMIX, {})
        stub = _StubEngine(job_id, cancel_at, used_stems)
        monkeypatch.setattr(remix, "_resolve_engine", stub.as_mix_engine)
        result = task(job_id, *args, **kw)
        out = tmp_path / "out"
        return result, stub, (list(out.iterdir()) if out.exists() else [])

    return _run


# ---------------------------------------------------------------------------
# The request models: closed option lists, no dead `preset`, config default bars
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model, base", [
    (DJRemixRequest, {"song_a": "a", "song_b": "b"}),
    (DJChainRequest, {"songs": ["a", "b"]}),
    (DJPreviewRequest, {"song_a": "a", "song_b": "b"}),
])
def test_unknown_options_are_refused_and_bars_default_to_the_planner(model, base):
    assert model(**base).transition_bars is None
    assert "preset" not in model.model_fields
    bad = [{"transition_effect": "Echo"}, {"transition_effect": "flanger"}]
    if model is not DJPreviewRequest:
        bad += [{"bridge_beat_mode": "strudel"}, {"bridge_beat_genre": "polka"}]
    for extra in bad:
        with pytest.raises(ValidationError):
            model(**base, **extra)


def test_bridge_genres_are_the_ones_the_beat_synth_knows():
    from typing import get_args

    from scripts.core.beat_synth import _PATTERNS
    assert set(get_args(BridgeBeatGenre)) == set(_PATTERNS)


def test_default_transition_bars_in_the_config_reaches_the_plan(run, monkeypatch):
    from scripts.core import dj_analysis
    assert run(remix.task_dj_remix, "A", "B")[0]["transition_bars"] == dj_analysis._TRANSITION_BARS
    monkeypatch.setattr(dj_analysis, "_TRANSITION_BARS", 24)
    assert run(remix.task_dj_remix, "A", "B")[0]["transition_bars"] == 24
    assert run(remix.task_dj_remix, "A", "B", transition_bars=8)[0]["transition_bars"] == 8


# ---------------------------------------------------------------------------
# Cancel
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("task, args, cancel_at", [
    (task, args, step)
    for task, args, steps in (
        (remix.task_dj_remix, ("A", "B"), ("analyze", "plan", "render", "master")),
        (remix.task_dj_chain, (["A", "B"],), ("analyze", "plan", "render", "master")),
        (remix.task_remix_preview, ("A", "B"), ("analyze", "plan", "render")),
    )
    for step in steps
])
def test_a_cancelled_render_stops_and_writes_nothing(run, task, args, cancel_at):
    result, stub, written = run(task, *args, cancel_at=cancel_at)
    assert result == {"cancelled": True}
    assert written == []
    if cancel_at in ("analyze", "plan"):
        assert "render" not in stub.steps, stub.steps


def test_progress_after_a_cancel_changes_and_emits_nothing(monkeypatch):
    current_user.set(DEFAULT_USER)
    job_id = job_store.create_job(JobType.DJ_REMIX, {})
    assert job_store.cancel_job(job_id) is True
    frames: list[str] = []
    monkeypatch.setattr(job_store, "_emit", lambda event, job: frames.append(event))
    job_store.update_job(job_id, progress=0.8, message="Mastering output…")
    job = job_store.get_job(job_id)
    assert job["message"] == "Cancelled by user"
    assert frames == []


# ---------------------------------------------------------------------------
# What the result says about the render
# ---------------------------------------------------------------------------

def test_the_cut_song_is_faded_before_mastering(run, monkeypatch):
    monkeypatch.setattr(remix, "_max_song_seconds", lambda: 1.0)   # the stub song fills the window
    _, stub, _ = run(remix.task_dj_remix, "A", "B")
    assert abs(float(stub.master_input[-1])) < 1e-6
    assert abs(float(stub.master_input[0])) == pytest.approx(0.5)


def test_a_chain_fades_out_only_when_its_last_song_was_cut(run, monkeypatch):
    seconds = {"Long": 1.0, "Short": 0.5}
    monkeypatch.setattr(remix, "_max_song_seconds", lambda: 1.0)
    monkeypatch.setattr(remix, "load_source_audio",
                        lambda name, sr=None, **kw: (np.zeros(int(seconds[name] * sr), dtype=np.float32), sr))
    _, stub, _ = run(remix.task_dj_chain, ["Short", "Long"])
    assert abs(float(stub.master_input[-1])) < 1e-6
    _, stub, _ = run(remix.task_dj_chain, ["Long", "Short"])
    assert np.all(stub.master_input == 0.5)        # untouched, sample for sample


@pytest.mark.parametrize("used", [True, False])
def test_stem_blend_reports_the_path_taken(run, tmp_path, monkeypatch, used):
    structures = iter([_structure(), _structure(key=("D", "major", "10B"))])
    real = _StubEngine.as_mix_engine
    monkeypatch.setattr(_StubEngine, "as_mix_engine",
                        lambda self: real(self)._replace(analyze=lambda audio, sr: next(structures)))
    for name in ("A", "B"):
        (tmp_path / "library" / name).mkdir(parents=True)
        (tmp_path / "library" / name / "vocals.wav").write_bytes(b"not audio")
    result, _, _ = run(remix.task_dj_remix, "A", "B", used_stems=used)
    assert result["stem_blend"] is used
    assert result["pitch_shift"] == (-2 if used else 0)   # what the engine did, not what it planned


@pytest.mark.parametrize("split, key_b, path", [
    (("A", "B"), ("F#", "major", "2B"), "split instruments"),   # the clash is cured by a key shift
    (("A",), ("F#", "major", "2B"), "whole songs"),
    ((), ("C", "major", "8B"), "whole songs"),
])
def test_the_preview_takes_the_path_of_the_full_mix(run, tmp_path, monkeypatch, split, key_b, path):
    """The preview always blended the whole songs, and planned without the key
    shift, so a pair of split songs was auditioned with another mix."""
    for name in split:
        (tmp_path / "library" / name).mkdir(parents=True)
        (tmp_path / "library" / name / "vocals.wav").write_bytes(b"not audio")
    real = _StubEngine.as_mix_engine
    seen = {}
    for task in (remix.task_dj_remix, remix.task_remix_preview):
        structures = iter([_structure(), _structure(key=key_b)])
        monkeypatch.setattr(_StubEngine, "as_mix_engine", lambda self, structures=structures: real(self)._replace(
            analyze=lambda audio, sr: next(structures)))
        result, stub, _ = run(task, "A", "B", transition_bars=16)
        seen[task] = (stub.path, result["transition_bars"], result["harmonic_score"], result["exit_time_a"])
    assert seen[remix.task_remix_preview] == seen[remix.task_dj_remix]
    assert seen[remix.task_dj_remix][0] == path


def test_the_engine_says_when_no_stem_loaded(tmp_path, monkeypatch):
    from scripts.core.dj_engine import DJEngine
    engine = DJEngine(sr=SR)
    monkeypatch.setattr(engine, "render", lambda *a, **k: np.zeros(8, dtype=np.float32))
    plan = plan_transition(_structure(), _structure())
    engine.render_stem_blend(np.zeros(SR), np.zeros(SR), plan,
                             stems_dir_a=tmp_path, stems_dir_b=tmp_path)
    assert engine.used_stems is False


def test_the_result_says_when_a_pair_fits_badly(run, monkeypatch):
    real = _StubEngine.as_mix_engine

    def warnings_for(song_b):
        structures = iter([_structure(), song_b])
        monkeypatch.setattr(_StubEngine, "as_mix_engine",
                            lambda self: real(self)._replace(analyze=lambda audio, sr: next(structures)))
        return run(remix.task_dj_remix, "A", "B")[0]["warnings"]

    assert warnings_for(_structure()) == []
    assert len(warnings_for(_structure(bpm=140.0, key=("F#", "major", "2B")))) == 2     # the keys and the tempo

    def fails(*a, **k):
        raise RuntimeError("no warning is worth a lost mix")

    from scripts.core import dj_analysis
    monkeypatch.setattr(dj_analysis, "mix_warnings", fails)
    assert warnings_for(_structure()) == []


@pytest.mark.parametrize("task, args, pairs", [
    (remix.task_dj_remix, ("A", "B"), ["A and B"]),
    (remix.task_dj_chain, (["A", "B", "C"],), ["A and B", "B and C"]),
])
def test_the_result_says_when_the_beats_may_fall_apart(run, monkeypatch, task, args, pairs):
    """The bars of B jump by half a beat, and there is no drum to tell where the beat
    is (the stub songs are silent). Every pair with B in it gets the warning."""
    from scripts.core import dj_analysis

    slipped = _structure()
    slipped.bars = [(t - 0.23, e - 0.23) if 17 <= i < 38 else (t, e) for i, (t, e) in enumerate(slipped.bars)]
    real = _StubEngine.as_mix_engine

    def warnings_with(second):
        songs = iter([_structure(), second, _structure()])
        monkeypatch.setattr(_StubEngine, "as_mix_engine",
                            lambda self: real(self)._replace(analyze=lambda audio, sr: next(songs)))
        return run(task, *args)[0]["warnings"]

    assert warnings_with(_structure()) == []
    said = warnings_with(slipped)
    assert [any(pair in text and "half a beat" in text for text in said) for pair in pairs] == [True] * len(pairs)
    assert len(said) == len(pairs)

    def fails(*a, **k):
        raise RuntimeError("no warning is worth a lost mix")

    monkeypatch.setattr(dj_analysis, "beat_warnings", fails)       # not checked is not the same as on the beat
    said = warnings_with(_structure())
    assert ["could not be compared" in text for text in said] == [True] * len(pairs)


@pytest.mark.parametrize("task, args", [
    (remix.task_dj_remix, ("A", "B")),
    (remix.task_dj_chain, (["A", "B", "C"],)),
])
def test_the_result_names_a_song_heard_at_the_wrong_speed(run, monkeypatch, task, args):
    from scripts.core import dj_analysis

    asked = []

    def speed_warnings(names, songs, audios, sr):
        assert len(names) == len(songs) == len(audios)
        asked.extend(names)
        return [f"The speed of {names[1]} may be heard wrong"]

    monkeypatch.setattr(dj_analysis, "speed_warnings", speed_warnings)
    assert run(task, *args)[0]["warnings"] == ["The speed of B may be heard wrong"]
    assert asked == (["A", "B"] if task is remix.task_dj_remix else ["A", "B", "C"])

    def fails(*a, **k):
        raise RuntimeError("no warning is worth a lost mix")

    monkeypatch.setattr(dj_analysis, "speed_warnings", fails)
    (said,) = run(task, *args)[0]["warnings"]
    assert "speed" in said and "could not be checked" in said


# ---------------------------------------------------------------------------
# A song that cannot be mixed fails with its name
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("task, args, need", [
    (remix.task_dj_remix, ("A", "Short One"), 8),
    (remix.task_dj_chain, (["A", "Short One"],), 8),
    (remix.task_dj_chain, (["A", "Short One", "C"],), 16),     # it comes in and it leaves
    (remix.task_remix_preview, ("A", "Short One"), 8),
])
def test_a_song_that_cannot_be_mixed_is_named(run, monkeypatch, task, args, need):
    real = _StubEngine.as_mix_engine

    def second_song(answer):
        calls = iter([_structure, answer, _structure])
        monkeypatch.setattr(_StubEngine, "as_mix_engine",
                            lambda self: real(self)._replace(analyze=lambda audio, sr: next(calls)()))

    second_song(lambda: _structure(n_bars=need))
    assert run(task, *args, transition_bars=8)[0]["output"]     # as many bars as the overlap is enough

    second_song(lambda: _structure(n_bars=need - 1))
    with pytest.raises(ValueError, match=rf"Short One.*{need - 1} bars.*{need}"):
        run(task, *args, transition_bars=8)

    def no_beats():
        raise ValueError("no beats or bars detected (0 beats in 9.0 s of audio)")

    second_song(no_beats)
    with pytest.raises(ValueError, match="Short One.*no beats"):
        run(task, *args, transition_bars=8)


# ---------------------------------------------------------------------------
# Key shift cap
# ---------------------------------------------------------------------------

def test_the_key_shift_cap_comes_from_the_config(monkeypatch):
    from scripts.core import dj_analysis
    from scripts.core.config import cfg
    assert dj_analysis._MAX_PITCH_SHIFT == cfg.remix.max_pitch_shift_semitones == 3
    a, b = _structure(key=("C", "major", "8B")), _structure(key=("F#", "major", "2B"))
    wide = plan_transition(a, b).suggested_pitch_shift
    assert 0 < abs(wide) <= 3
    monkeypatch.setattr(dj_analysis, "_MAX_PITCH_SHIFT", 0)
    assert plan_transition(a, b).suggested_pitch_shift == 0.0


# ---------------------------------------------------------------------------
# Keys: fit, clash, unknown
# ---------------------------------------------------------------------------

def test_a_real_clash_shortens_the_overlap():
    """C major into F# major shares two of seven notes. No patching here: the
    old score never fell below 0.89, so this branch never ran."""
    plan = plan_transition(_structure(), _structure(key=("F#", "major", "2B")), transition_bars=16)
    assert plan.harmonic_score == 0.0
    assert plan.transition_bars == 8
    near = plan_transition(_structure(), _structure(key=("G", "major", "9B")), transition_bars=16)
    assert near.transition_bars == 16


def test_a_key_shift_that_cures_the_clash_keeps_the_overlap():
    plan = plan_transition(_structure(), _structure(key=("F#", "major", "2B")),
                           transition_bars=16, can_shift_key=True)
    assert plan.harmonic_score >= 0.8
    assert plan.transition_bars == 16


def test_an_unsure_section_key_gives_way_to_the_whole_song():
    b = _structure()
    for sec in b.sections:
        sec.key_name, sec.mode, sec.camelot = "F#", "major", "2B"
        sec.key_confidence = 0.6   # r = 0.2: what noise reaches
    assert plan_transition(_structure(), b).harmonic_score == 1.0
    for sec in b.sections:
        sec.key_confidence = 0.95
    assert plan_transition(_structure(), b).harmonic_score == 0.0


def test_a_failed_key_detection_names_no_key(monkeypatch):
    from scripts.core import key_detection
    silent = key_detection.detect_key(np.zeros(SR * 3, dtype=np.float32), SR)
    monkeypatch.setattr(key_detection, "_apply_hpss", lambda *a, **k: 1 / 0)
    broken = key_detection.detect_key(np.ones(SR, dtype=np.float32), SR)
    for result in (silent, broken):
        assert (result.key_name, result.mode, result.camelot) == ("", "", "")
        assert result.confidence == 0.0
    assert key_detection.key_consonance("", "", "C", "major") == 0.5


def test_one_semitone_up_is_the_modulated_boost():
    from scripts.core.key_detection import camelot_modulation
    assert camelot_modulation("8B", "3B")["type"] == "modulated_boost"     # C to C#
    assert camelot_modulation("8B", "1B")["type"] == "non_standard"        # C to B


def test_the_diagonal_move_is_not_an_adjacent_one():
    from scripts.core.music_intelligence import _camelot_move_analysis
    from scripts.core.recommend import _camelot_score
    assert _camelot_move_analysis("8A", "9A")[1] == "adjacent"
    score, move, _ = _camelot_move_analysis("8A", "9B")
    assert move == "diagonal" and score < 0.85
    assert _camelot_score("8A", "9B") == score
    assert _camelot_score("8A", "") is None and _camelot_score("8A", "99Z") is None


def test_an_unknown_key_profile_is_refused(run):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from scripts.api.routers import analysis
    from scripts.core.dj_analysis import analyze_structure

    app = FastAPI()
    app.include_router(analysis.router)
    client = TestClient(app)
    assert client.post("/analyze?key_profile=bogus", json={"song": "x"}).status_code == 422
    assert client.get("/analysis/v1/x/structure?key_profile=bogus").status_code == 422
    with pytest.raises(ValueError, match="key profile"):
        analyze_structure(np.zeros(SR, dtype=np.float32), SR, key_profile="bogus")


# ---------------------------------------------------------------------------
# Bars and sections
# ---------------------------------------------------------------------------

def test_beats_follow_an_octave_corrected_tempo():
    from scripts.core.beat_tracker import beats_at_octave
    at_120 = np.arange(0, 10, 0.5)
    np.testing.assert_allclose(beats_at_octave(at_120[::2], 120.0), at_120[:-1])
    np.testing.assert_allclose(beats_at_octave(at_120, 60.0), at_120[::2])
    np.testing.assert_allclose(beats_at_octave(at_120, 121.0), at_120)


def test_the_tracker_hands_out_bars_at_its_own_tempo(monkeypatch):
    from scripts.core import beat_tracker
    rng = np.random.default_rng(0)
    y = np.zeros(20 * 22050, dtype=np.float32)
    for k in range(40):
        s = int(k * 0.5 * 22050)
        y[s:s + 400] += rng.standard_normal(400).astype(np.float32) * np.exp(-np.arange(400) / 80)
    for bpm in (60.0, 120.0, 240.0):
        monkeypatch.setattr(beat_tracker, "resolve_bpm_octave", lambda *a, bpm=bpm, **k: bpm)
        result = beat_tracker.LibrosaBeatTracker().track(y, 22050)
        bar = float(np.median(np.diff(result.downbeat_times)))
        assert bar == pytest.approx(240.0 / bpm, rel=0.05), bpm


def test_predicted_downbeats_set_the_bars():
    """Two pickup beats before bar 1: counting fours from the first beat would
    put every bar two beats out."""
    from scripts.core.dj_analysis import _bars_from_downbeats
    beats = np.arange(0.0, 9.0, 0.5)
    built, bars = _bars_from_downbeats(beats, np.array([1.0, 3.0, 5.0, 7.0]))
    assert bars == [(1.0, 3.0), (3.0, 5.0), (5.0, 7.0)]
    assert [(b.bar, b.beat_in_bar) for b in built[:7]] == [
        (-1, 3), (-1, 4), (0, 1), (0, 2), (0, 3), (0, 4), (1, 1)]


def test_sections_cover_every_bar():
    from scripts.core.dj_analysis import _label_sections
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = int(rng.integers(8, 90))
        bars = [(2.0 * i, 2.0 * i + 2.0) for i in range(n)]
        sections = _label_sections(list(rng.random(n)), list(rng.random(n)), bars)
        assert sections[0].start_bar == 0 and sections[-1].end_bar == n
        for left, right in zip(sections, sections[1:], strict=False):
            assert left.end_bar == right.start_bar and left.end_time == right.start_time


# ---------------------------------------------------------------------------
# Recommendations and the similarity index
# ---------------------------------------------------------------------------

def _tree(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def library(tmp_path, monkeypatch):
    """Three short songs; `Known` and `Source` are analysed, `Raw` is not."""
    import soundfile as sf

    from scripts.core import music_index
    root = tmp_path / "songs"
    t = np.arange(12 * 22050) / 22050
    for name in ("Source", "Known", "Raw"):
        (root / name).mkdir(parents=True)
        y = 0.2 * np.sin(2 * np.pi * 220 * t)
        y[(t % 0.5) < 0.01] += 0.7
        sf.write(str(root / name / "full.wav"), y.astype(np.float32), 22050)
    for name, camelot in (("Source", "8B"), ("Known", "9B")):
        (root / name / "meta.json").write_text(json.dumps(
            {"bpm": 120.0, "camelot": camelot, "energy_mean": 0.5,
             "key": "C" if name == "Source" else "G", "mode": "major"}))
    monkeypatch.setattr(paths, "LIBRARY_DIR", root)
    monkeypatch.setattr(music_index, "LIBRARY_DIR", root)
    monkeypatch.setattr(music_index, "INDEX_PATH", tmp_path / "index.json")
    monkeypatch.setattr(music_index, "DATA_DIR", tmp_path)
    monkeypatch.setattr(music_index, "_index", None, raising=False)
    return root


def test_a_known_match_beats_a_song_nobody_analysed(library, monkeypatch):
    from scripts.core import recommend
    monkeypatch.setattr(recommend, "_quick_bpm", lambda name, **k: 120.0)
    ranked = recommend.get_recommendations(library / "Source", library)
    assert [r["name"] for r in ranked] == ["Known", "Raw"]
    assert ranked[1]["harmonic_score"] is None and ranked[0]["harmonic_score"] == 0.9
    # a real 0.5 (three wheel steps) is a score, not a gap in the data
    assert recommend._camelot_score("8B", "11B") == 0.5
    assert recommend._composite_score(1.0, 0.05, 0.5) < recommend._composite_score(1.0, None, None)


def test_recommend_and_similar_write_nothing(library, tmp_path, monkeypatch):
    from scripts.core import music_index, recommend
    before = _tree(library)
    recommend._quick_bpm_memo.clear()
    assert any(r["name"] == "Raw" for r in recommend.get_recommendations(library / "Source", library))
    index = music_index.MusicIndex()
    assert index.upsert_song("Raw", persist=False) is True
    assert "Raw" in index._songs
    assert _tree(library) == before
    assert not (tmp_path / "index.json").exists()


def test_the_recommend_command_reads_the_library(library, monkeypatch, capsys):
    """It used to read a database that nothing fills, so it knew no song at all."""
    from scripts import remixmate_cli
    from scripts.core import recommend

    def ask(*args):
        parsed = remixmate_cli.build_parser().parse_args(["recommend", *args])
        return parsed.func(parsed), capsys.readouterr().out

    monkeypatch.setattr(recommend, "_quick_bpm", lambda name, **k: 120.0)
    for name, bpm, camelot in (("Far Tempo", 150.0, "8B"), ("Far Key", 120.0, "2B")):
        (library / name).mkdir()
        (library / name / "full.wav").write_bytes((library / "Known" / "full.wav").read_bytes())
        (library / name / "meta.json").write_text(json.dumps({"bpm": bpm, "camelot": camelot, "energy_mean": 0.5}))
    before = _tree(library)

    code, shown = ask("--base", "Source")
    assert code == 0 and "Known" in shown and "Raw" in shown
    code, shown = ask("--base", "Source", "--filter", "key_compatible")
    assert code == 0 and "Known" in shown and "Far Tempo" in shown
    assert "Far Key" not in shown and "Raw" not in shown      # it clashes; its key is unknown
    _, shown = ask("--base", "Source", "--filter", "tempo_compatible")
    assert "Known" in shown and "Raw" in shown and "Far Key" in shown and "Far Tempo" not in shown
    _, shown = ask("--base", "Source", "--filter", "tempo_compatible", "--top", "1")
    assert "Known" in shown and "Raw" not in shown

    code, shown = ask("--base", "Nobody")
    assert code == 1 and "Nobody" in shown and "remixmate add" in shown
    assert _tree(library) == before


def test_related_keys_are_close_in_the_similarity_vector():
    from scripts.core.music_index import _build_vector

    def key(name, mode):
        return _build_vector({"bpm": 120.0, "key": name, "mode": mode})[1:13]
    c = key("C", "major")
    assert float(c @ key("A", "minor")) == pytest.approx(1.0)
    assert float(c @ key("G", "major")) == pytest.approx(6 / 7)
    assert float(c @ key("F#", "major")) == pytest.approx(2 / 7)
    assert not key("", "").any()


def test_an_index_from_before_the_scale_vector_is_converted(library, tmp_path):
    from scripts.core import music_index
    index = music_index.MusicIndex()
    index.upsert_song("Known")
    raw = json.loads((tmp_path / "index.json").read_text())
    want = raw["songs"]["Known"]["vector"]
    raw["version"] = 2
    raw["songs"]["Known"]["vector"] = want[:1] + [0.0] * 7 + [1.0] + [0.0] * 4 + want[13:]   # G
    (tmp_path / "index.json").write_text(json.dumps(raw))
    np.testing.assert_allclose(music_index.MusicIndex()._songs["Known"].vector, want, atol=1e-6)


# ---------------------------------------------------------------------------
# The analysis pipeline
# ---------------------------------------------------------------------------

@pytest.fixture
def analysed(library, monkeypatch):
    """The library with the slow parts of an analysis stubbed."""
    from scripts.core import analysis_pipeline, dj_analysis, genre
    structure = _structure()
    structure.phrase_boundaries = [0.0, 16.0]
    structure.drop_position = 4.0
    calls = []

    def _analyze(audio, sr, **kw):
        calls.append((len(audio) / sr, kw))
        return structure
    monkeypatch.setattr(dj_analysis, "analyze_structure", _analyze)
    monkeypatch.setattr(genre, "detect_genre", lambda audio, sr: SimpleNamespace(
        genre="house", confidence=0.4, runner_up="techno"))
    monkeypatch.setattr(dj_analysis, "find_phrase_boundaries", lambda audio, sr: [0.0, 16.0, 150.0])
    return SimpleNamespace(run=analysis_pipeline.run_song_analysis, root=library, calls=calls,
                           pipeline=analysis_pipeline)


def test_cues_are_phrase_boundaries_of_the_whole_song(analysed, monkeypatch):
    analysed.run("Raw")
    doc = json.loads((analysed.root / "Raw" / "analysis.json").read_text())
    assert doc["phrase_boundaries"] == [0.0, 16.0]
    assert [s["type"] for s in doc["sections"]] == ["intro", "outro"]
    monkeypatch.setattr(analysed.pipeline, "_ANALYSIS_SECONDS", 5.0)   # the song is 12 s
    analysed.run("Raw")
    doc = json.loads((analysed.root / "Raw" / "analysis.json").read_text())
    assert doc["phrase_boundaries"] == [0.0, 16.0, 150.0]
    meta = json.loads((analysed.root / "Raw" / "meta.json").read_text())
    assert meta["duration"] == 12.0 and meta["drop_position"] == 4.0


def test_a_song_with_only_the_enhanced_file_is_analysed(analysed):
    (analysed.root / "Raw" / "full.wav").rename(analysed.root / "Raw" / "full_enhanced.wav")
    assert analysed.run("Raw")["bpm"] == 120.0


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes anywhere")
def test_an_analysis_that_cannot_be_saved_fails(analysed, monkeypatch):
    from scripts.api.task_modules import analysis as tasks
    monkeypatch.setattr(tasks, "LIBRARY_DIR", analysed.root)
    folder = analysed.root / "Raw"
    folder.chmod(0o500)
    try:
        assert "meta.json" in analysed.run("Raw")["save_error"]
        job_id = job_store.create_job(JobType.ANALYZE, {})
        with pytest.raises(RuntimeError, match="not saved"):
            tasks.task_analyze(job_id, "Raw")
        batch = tasks.task_analyze_missing(job_id)
        assert [f["song"] for f in batch["failed"]] == ["Raw"]
    finally:
        folder.chmod(0o700)


def test_the_structure_route_analyses_a_song_once(analysed, monkeypatch):
    from scripts.api.routers import analysis
    first = analysis._song_structure("Raw", "auto")
    assert analysis._song_structure("Raw", "auto") is first
    assert len(analysed.calls) == 1
    analysis._song_structure("Raw", "ks")          # another profile is another answer
    os.utime(analysed.root / "Raw" / "full.wav", (1, 1))
    analysis._song_structure("Raw", "auto")        # and so is a changed file
    assert len(analysed.calls) == 3


def test_hot_cues_reach_the_end_of_the_song(library):
    import xml.etree.ElementTree as ET

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from scripts.api.routers import library as routes

    boundaries = [16.0 * i for i in range(20)]
    (library / "Known" / "analysis.json").write_text(json.dumps(
        {"bpm": 120.0, "phrase_boundaries": boundaries, "duration": 320.0}))
    app = FastAPI()
    app.include_router(routes.router)
    monkey = pytest.MonkeyPatch()
    with monkey.context() as m:
        m.setattr(routes, "_require_song", lambda name: library / name)
        reply = TestClient(app).get("/library/Known/export-cues?fmt=rekordbox")
    assert reply.status_code == 200, reply.text
    marks = ET.fromstring(reply.text).iter("POSITION_MARK")
    hot = [float(m.get("Start")) for m in marks if m.get("Type") == "0"]
    assert len(hot) == 8 and hot[0] == 0.0 and hot[-1] == boundaries[-1]
    assert set(hot) <= set(boundaries)


# ---------------------------------------------------------------------------
# The rendered transition window
# ---------------------------------------------------------------------------

def _music(seconds: float, seed: int, level: float = 0.2) -> np.ndarray:
    """Steady broadband noise: any step in level or balance shows."""
    y = np.random.default_rng(seed).standard_normal(int(seconds * SR)).astype(np.float32)
    return level * y / float(np.abs(y).max()) * 3.0


def _db(x: np.ndarray) -> float:
    return 20.0 * float(np.log10(max(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))), 1e-9)))


def _highs(x: np.ndarray) -> float:
    """Level above 5 kHz, dB."""
    power = np.abs(np.fft.rfft(x)) ** 2
    return 10.0 * float(np.log10(power[np.fft.rfftfreq(len(x), 1 / SR) > 5000.0].sum()))


def _short_plan(bars: int = 8, **over):
    plan = plan_transition(_structure(n_bars=32), _structure(n_bars=32), transition_bars=bars)
    for name, value in over.items():
        setattr(plan, name, value)
    return plan


def test_song_b_arrives_at_full_brightness():
    """The slow fades stopped at 85 percent, so B's highs jumped 1.4 dB where
    the window ended. B plays steady noise: its last window second must match
    the first second after."""
    from scripts.core.dj_engine import DJEngine
    plan = _short_plan(exit_time_a=16.0, entry_time_b=0.0)
    mix = DJEngine(sr=SR).render(np.zeros(40 * SR, dtype=np.float32), _music(40, 1), plan,
                                 transition_effect="none")
    end = int((16.0 + plan.transition_seconds) * SR)
    half = SR // 2
    assert _highs(mix[end - half:end]) == pytest.approx(_highs(mix[end:end + half]), abs=0.5)


def test_the_window_starts_on_the_untouched_song():
    """The band split turns the phase, so cutting straight to it clicks."""
    from scripts.core.dj_engine import DJEngine
    t = np.arange(8 * SR) / SR
    a = (0.4 * np.cos(2 * np.pi * 150.0 * t)).astype(np.float32)
    faded = DJEngine(sr=SR)._apply_dynamic_eq_fade(a, 4 * SR, direction="out")
    cut = 4 * SR
    normal = float(np.abs(np.diff(a)).max())
    assert float(np.abs(np.diff(faded[cut - 200:cut + 200])).max()) < 1.5 * normal


def test_a_chain_of_two_is_the_two_song_mix():
    """render() and render_chain() share one window, so a fix reaches both."""
    from scripts.core.dj_engine import DJEngine
    a, b, plan = _music(40, 1), _music(40, 2), _short_plan()
    engine = DJEngine(sr=SR)
    np.testing.assert_allclose(engine.render_chain([a, b], [plan], transition_effect="filter"),
                               engine.render(a, b, plan, transition_effect="filter"), atol=1e-6)


def test_chain_echo_and_bridge_beat_run_at_the_chain_tempo(run, monkeypatch):
    from scripts.core import beat_synth, dj_engine
    echoes, beats = [], []
    monkeypatch.setattr(dj_engine, "_apply_echo_out", lambda x, sr, bpm: echoes.append(bpm) or x)
    plans = [_short_plan(bpm_a=120.0, bpm_b=126.0), _short_plan(bpm_a=126.0, bpm_b=122.0)]
    songs = [_music(30, i) for i in range(3)]
    dj_engine.DJEngine(sr=SR).render_chain(songs, plans, transition_effect="echo")
    assert echoes == [120.0, 120.0]

    monkeypatch.setattr(beat_synth, "render_beat",
                        lambda bpm, **k: beats.append(bpm) or np.zeros(100, dtype=np.float32))
    structures = iter([_structure(120.0), _structure(126.0), _structure(122.0)])
    monkeypatch.setattr(_StubEngine, "_step", lambda self, name: None)
    real = _StubEngine.as_mix_engine
    monkeypatch.setattr(_StubEngine, "as_mix_engine",
                        lambda self: real(self)._replace(analyze=lambda audio, sr: next(structures)))
    run(remix.task_dj_chain, ["A", "B", "C"], bridge_beat_mode="auto")
    assert beats == [120.0, 120.0]


@pytest.mark.parametrize("entry_bar, exit_bar", [
    (8, 40),    # in order
    (40, 16),   # late entry, early exit
    (56, 16),   # so late that the exit window no longer fits behind the entry window
])
def test_a_middle_song_plays_forward_without_a_gap(entry_bar, exit_bar):
    """The middle song is a tone that rises steadily, so its pitch tells which
    second of it plays; the songs around it are silent."""
    from scripts.core.dj_engine import DJEngine
    bar, seconds = 2.0, 128.0
    t = np.arange(int(seconds * SR)) / SR
    middle = (0.5 * np.sin(2 * np.pi * (300.0 * t + 20.0 * t ** 2))).astype(np.float32)   # 300 Hz + 40 per second
    silence = np.zeros(int(40 * SR), dtype=np.float32)
    plans = [_short_plan(exit_time_a=16.0, entry_time_b=entry_bar * bar),
             _short_plan(exit_time_a=exit_bar * bar, entry_time_b=0.0)]
    mix = DJEngine(sr=SR).render_chain([silence, middle, silence], plans, transition_effect="none")

    step = SR // 4
    pieces = mix[: len(mix) // step * step].reshape(-1, step)
    heard = np.flatnonzero(np.abs(pieces).max(axis=1) > 0.05)
    assert np.all(np.diff(heard) == 1), "a hole in the middle song"
    pitch = np.abs(np.fft.rfft(pieces[heard] * np.hanning(step))).argmax(axis=1) * SR / step
    assert np.diff((pitch - 300.0) / 40.0) == pytest.approx(0.25, abs=0.15)
    if (entry_bar, exit_bar) == (8, 40):
        assert len(mix) == int((16 + 16 + (40 - 16) * bar + 16 + 24) * SR)


def test_the_stem_window_is_as_loud_as_the_songs_around_it(tmp_path):
    """Stems normalised to a loudness target add up to another level than the
    quiet songs they came from; both seams stepped by it."""
    import soundfile as sf

    from scripts.core.dj_engine import DJEngine
    songs = {}
    for name, seed in (("A", 1), ("B", 11)):
        (tmp_path / name).mkdir()
        parts = [_music(40, seed + i, level=0.02) for i in range(4)]
        for stem, part in zip(("vocals", "drums", "bass", "other"), parts, strict=True):
            sf.write(str(tmp_path / name / f"{stem}.wav"), part, SR, subtype="FLOAT")
        songs[name] = sum(parts)
    plan = _short_plan(exit_time_a=16.0, entry_time_b=0.0)
    mix = DJEngine(sr=SR).render_stem_blend(
        songs["A"], songs["B"], plan, stems_dir_a=tmp_path / "A", stems_dir_b=tmp_path / "B")
    start, end = 16 * SR, int((16.0 + plan.transition_seconds) * SR)
    for seam in (start, end):
        step = _db(mix[seam:seam + SR // 2]) - _db(mix[seam - SR // 2:seam])
        assert abs(step) < 2.0, f"{step:+.1f} dB at {seam / SR:.0f} s"


def test_a_chosen_effect_is_heard_when_both_songs_are_split(tmp_path):
    """The stem path read the effect only to look for `stepped`, so a chosen
    echo, filter or reverb was dropped without a word."""
    import soundfile as sf

    from scripts.core.dj_engine import DJEngine
    songs = {}
    for name, seed in (("A", 1), ("B", 11)):
        (tmp_path / name).mkdir()
        parts = [_music(40, seed + i, level=0.02) for i in range(4)]
        for stem, part in zip(("vocals", "drums", "bass", "other"), parts, strict=True):
            sf.write(str(tmp_path / name / f"{stem}.wav"), part, SR, subtype="FLOAT")
        songs[name] = sum(parts)
    plan = _short_plan(exit_time_a=16.0, entry_time_b=0.0)

    def window(effect: str) -> np.ndarray:
        return DJEngine(sr=SR).render_stem_blend(
            songs["A"], songs["B"], plan, stems_dir_a=tmp_path / "A", stems_dir_b=tmp_path / "B",
            full_output=False, transition_effect=effect)

    plain = window("none")
    np.testing.assert_array_equal(window("auto"), plain)       # the automatic choice adds nothing here
    made = {effect: window(effect) for effect in ("echo", "filter", "reverb")}
    for effect, audio in made.items():
        assert float(np.abs(audio - plain).max()) > 0.01, effect
    assert _highs(made["filter"]) < _highs(plain)              # the sweep takes song A's highs away
    assert float(np.abs(made["echo"] - made["reverb"]).max()) > 0.01


def test_spectral_sync_leaves_the_bass_and_the_silent_half_alone():
    from scripts.core.spectral_sync import sync_transition_spectrum
    t = np.arange(48 * SR) / SR
    bass = 0.3 * np.sin(2 * np.pi * 90.0 * t)
    dark = _music(48, 3, level=0.05)
    dark = np.convolve(dark, np.ones(24) / 24, mode="same")
    bright = _music(48, 4, level=0.05)
    mix = (bass + np.where(t < 32.0, dark, bright)).astype(np.float32)
    whole, _ = sync_transition_spectrum(mix, SR, 16.0, 16.0, max_db=6.0)
    late, _ = sync_transition_spectrum(mix, SR, 16.0, 16.0, max_db=6.0, b_enters=0.5)

    def low(x):
        spec = np.fft.rfft(x[18 * SR:30 * SR])
        return spec[np.fft.rfftfreq(12 * SR, 1 / SR) <= 130.0]
    assert float(np.abs(low(whole) - low(mix)).max()) < 0.01 * float(np.abs(low(mix)).max())

    # B is silent until halfway: the first half must not lean toward its sound
    def lean(x):
        return _highs(x[21 * SR:23 * SR]) - _highs(mix[21 * SR:23 * SR])
    assert lean(whole) > 1.0
    assert abs(lean(late)) < 0.5 * lean(whole)
