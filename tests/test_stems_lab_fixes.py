"""
tests/test_stems_lab_fixes.py

One check per closed stems, Instrument Lab, setlist and legacy analysis item of
the backlog (the MX ids in the git log). No Demucs run: subprocess is faked.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("fastapi")

from pydantic import ValidationError  # noqa: E402

from scripts.api.schemas import InstrumentLabRequest  # noqa: E402
from scripts.core import paths, stems  # noqa: E402

SR = 44100
STEMS = ("vocals", "drums", "bass", "other")
# Demucs gain: far apart in level, and quiet in sum
LEVELS = {"vocals": 0.02, "drums": 0.2, "bass": 0.1, "other": 0.01}


def _tone(freq: float, seconds: float = 3.0, level: float = 0.1, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (level * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture
def library(tmp_path, monkeypatch):
    lib = tmp_path / "library"
    lib.mkdir()
    monkeypatch.setattr(paths, "LIBRARY_DIR", lib)
    return lib


@pytest.fixture
def split(library, monkeypatch):
    """Split a song with a Demucs that writes the given stems."""
    song = library / "Song"
    song.mkdir()
    sf.write(str(song / "full.wav"), _tone(440), SR)

    def go(names=STEMS):
        def demucs(cmd, **_):
            out = Path(cmd[cmd.index("-o") + 1]) / "htdemucs" / Path(cmd[-1]).stem
            out.mkdir(parents=True)
            for i, name in enumerate(names):
                sf.write(str(out / f"{name}.wav"), _tone(200.0 * (i + 1), level=LEVELS[name]), SR)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        monkeypatch.setattr(stems.subprocess, "run", demucs)
        return stems.separate_song_stems("Song", enhance=False)
    return song, go


# ---------------------------------------------------------------------------
# Stems
# ---------------------------------------------------------------------------

def test_stems_keep_the_level_demucs_gave_them(split):
    """Their sum is the song's only source once full.wav is pruned."""
    song, go = split
    assert go().success
    for name, level in LEVELS.items():
        audio, _ = sf.read(str(song / f"{name}.wav"))
        assert float(np.abs(audio).max()) == pytest.approx(level, rel=0.02), name


def test_an_incomplete_split_fails_and_leaves_the_old_stems(split):
    song, go = split
    sf.write(str(song / "vocals.wav"), _tone(300, level=0.33), SR)
    result = go(names=("vocals", "drums", "bass"))
    assert not result.success
    assert "other" in result.error
    assert float(np.abs(sf.read(str(song / "vocals.wav"))[0]).max()) == pytest.approx(0.33, rel=0.02)
    assert not (song / "drums.wav").exists()


def test_a_second_split_replaces_compressed_stems(split):
    from scripts.core.audio_source import stem_files
    song, go = split
    for name in STEMS:
        sf.write(str(song / f"{name}.flac"), _tone(300, level=0.33), SR)
    assert go().success
    assert [p.name for p in stem_files("Song")] == [f"{s}.wav" for s in STEMS]


def test_the_enhancer_limits_peaks_and_keeps_the_level():
    from scripts.core.audio_enhance import apply_true_peak_limiter
    audio = _tone(220, seconds=4.0, level=0.25)
    audio[2 * SR:2 * SR + SR // 5] *= 6.0   # a loud hit, peak 1.5
    out = apply_true_peak_limiter(audio, SR, -1.0)
    assert float(np.abs(out).max()) <= 0.892
    np.testing.assert_allclose(out[:SR], audio[:SR], atol=2e-3)


# ---------------------------------------------------------------------------
# Songs without full.wav
# ---------------------------------------------------------------------------

@pytest.fixture
def pruned(library):
    """A song whose full.wav is gone and whose stems are FLAC."""
    song = library / "Pruned"
    song.mkdir()
    for i, name in enumerate(STEMS):
        sf.write(str(song / f"{name}.flac"), _tone(200.0 * (i + 1), level=0.1), SR)
    return song


def test_style_transfer_and_inpainting_find_a_pruned_song(pruned):
    from scripts.core import inpainting, style_transfer
    config = style_transfer.StyleTransferConfig(
        description="x", source_stem="full", source_start_sec=1.0, source_clip_sec=1.5)
    audio, sr = style_transfer._load_source_audio("Pruned", config)
    assert (len(audio), sr) == (int(1.5 * SR), SR)

    whole, _ = inpainting._load_stem("Pruned", "full", duration_sec=1.0)
    one, _ = inpainting._load_stem("Pruned", "drums", duration_sec=1.0)
    assert float(np.sqrt(np.mean(whole ** 2))) == pytest.approx(
        2 * float(np.sqrt(np.mean(one ** 2))), rel=0.05)   # four equal tones against one
    with pytest.raises(FileNotFoundError):
        inpainting._load_stem("Nobody", "full")


def test_the_tokenizer_reads_compressed_stems(pruned, monkeypatch):
    from scripts.core import codec_tokens
    monkeypatch.setattr(codec_tokens, "log_audit", lambda *a, **k: None)
    seen = []

    def encode(*args, **kwargs):
        seen.append(1)
        raise RuntimeError("no codec here")
    monkeypatch.setattr(codec_tokens, "encode_audio", encode, raising=False)
    result = codec_tokens.tokenize_stems("Pruned")
    assert "No stems found" not in (result.error or "")


# ---------------------------------------------------------------------------
# Instrument Lab
# ---------------------------------------------------------------------------

def test_the_full_permutation_has_a_size_limit():
    songs = ["a", "b", "c", "d"]
    with pytest.raises(ValidationError, match="256 mixes"):
        InstrumentLabRequest(songs=songs, mode="all")
    with pytest.raises(ValidationError):
        InstrumentLabRequest(songs=songs, mode="all", target_duration=30)
    assert InstrumentLabRequest(songs=songs, mode="all", target_duration=10)
    assert InstrumentLabRequest(songs=songs)
    for bad in ({"mode": "everything"}, {"swap_stems": ["cowbell"]}):
        with pytest.raises(ValidationError):
            InstrumentLabRequest(songs=songs, **bad)


def test_a_letter_names_the_same_song_in_every_combo():
    from scripts.core.instrument_lab import (
        _combo_filename,
        enumerate_combos,
        enumerate_targeted_swaps,
    )
    songs = ["Zebra", "Apple", "Mango"]
    for combo in enumerate_combos(songs) + enumerate_targeted_swaps(songs):
        expected = {s: "ABC"[songs.index(combo.mapping[s])] for s in STEMS}
        assert combo.short_label() == " ".join(f"{s[0].upper()}:{expected[s]}" for s in STEMS)
        assert _combo_filename(combo, 7) == \
            f"combo_007_{''.join(s[0] + expected[s] for s in STEMS)}.wav"


def test_the_lab_never_assumes_a_tempo(pruned, library, monkeypatch):
    from scripts.core import instrument_lab, recommend
    monkeypatch.setattr(recommend, "_quick_bpm", lambda name: 126.0)
    recommend._quick_bpm_memo.clear()
    assert instrument_lab._get_song_bpm("Pruned") == 126.0
    (library / "Silent").mkdir()
    combo = instrument_lab.InstrumentCombo(
        mapping={"vocals": "Pruned", "drums": "Silent", "bass": "Pruned", "other": "Pruned"})
    result = instrument_lab.render_combo(combo)
    recommend._quick_bpm_memo.clear()
    assert not result.success
    assert "No tempo for 'Silent'" in result.error


# ---------------------------------------------------------------------------
# Legacy key detectors, genre confidence, key names
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("root,minor,key,number", [
    (1, False, "C#", 3), (9, False, "A", 11), (9, True, "Am", 8), (1, True, "C#m", 12)])
def test_legacy_detectors_name_the_key_they_found(monkeypatch, root, minor, key, number):
    import librosa

    from scripts.core.metrics import AudioMetrics
    from scripts.core.musical_analysis import MAJOR_PROFILE, MINOR_PROFILE, MusicalAnalyzer
    chroma = np.roll(MINOR_PROFILE if minor else MAJOR_PROFILE, root)[:, None]
    monkeypatch.setattr(librosa.feature, "chroma_cqt", lambda **k: np.repeat(chroma, 4, axis=1))
    audio = np.zeros(SR, dtype=np.float32)
    assert AudioMetrics().detect_key(audio, SR) == key
    found = MusicalAnalyzer(SR)._detect_key_chroma(audio)
    assert (found.key, found.camelot_number, found.is_major) == (key, number, not minor)


def test_genre_confidence_is_the_margin_over_the_runner_up(monkeypatch):
    """It used to divide the best score by itself: always 100 percent."""
    from scripts.core import genre
    result = genre.detect_genre(_tone(100, seconds=6.0))
    assert 0.5 <= result.confidence < 1.0


def test_c_sharp_minor_has_a_camelot_code():
    from scripts.core.track_metadata import key_to_camelot
    assert key_to_camelot("C#", "minor") == key_to_camelot("Db", "minor") == "12A"
    assert key_to_camelot("Cb", "minor") == key_to_camelot("B", "minor") == "10A"


# ---------------------------------------------------------------------------
# Setlist
# ---------------------------------------------------------------------------

def _nodes(n):
    from scripts.core.setlist_planner import TrackNode
    return [TrackNode(name=f"T{i}", artist="", bpm=124.0, camelot="8A", energy=0.5) for i in range(n)]


def test_a_lyric_link_pulls_its_own_pair_together():
    """The bonus used to raise the second song's energy, for every neighbour."""
    from scripts.core.setlist_planner import SetlistPlanner
    tracks = _nodes(6)
    order = [r["name"] for r in SetlistPlanner().optimize(
        tracks, start_track="T0", pair_bonus={("T0", "T4"): 0.3, ("T4", "T2"): 0.3})]
    assert order[:3] == ["T0", "T4", "T2"]
    assert {t.energy for t in tracks} == {0.5}


def test_each_row_shows_its_own_arc_target():
    from scripts.core.setlist_planner import EnergyArc, SetlistPlanner, _arc_target_energy
    rows = SetlistPlanner().optimize(_nodes(5), arc=EnergyArc.RAMP_UP)
    assert [r["arc_target_energy"] for r in rows] == [
        round(_arc_target_energy(i / 5, EnergyArc.RAMP_UP), 3) for i in range(5)]


def test_a_setlist_has_a_size_limit():
    from scripts.api.routers.setlist import _MAX_TRACKS, OptimizeRequest
    track = {"title": "T", "artist": "", "bpm": 124.0, "camelot": "8A"}
    assert OptimizeRequest(tracks=[track] * _MAX_TRACKS)
    with pytest.raises(ValidationError):
        OptimizeRequest(tracks=[track] * (_MAX_TRACKS + 1))
