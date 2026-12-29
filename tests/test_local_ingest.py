"""
tests/test_local_ingest.py: `remixmate add FILE` puts one of the user's own
audio files in the library. The library is a temporary folder here.
"""

import numpy as np
import pytest
import soundfile as sf

from scripts import remixmate_cli
from scripts.core import analysis_pipeline, local_ingest, paths, stems
from scripts.core.audio_source import load_source_audio
from scripts.core.library import LibraryManager
from scripts.core.license import LicenseType, load_license

SR = 44100


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "library"
    manager = LibraryManager(library_dir=root)
    monkeypatch.delenv("REMIXMATE_LICENSE_ENFORCE", raising=False)
    monkeypatch.setattr(paths, "LIBRARY_DIR", root)
    monkeypatch.setattr(local_ingest, "get_library_manager", lambda: manager)
    return root


@pytest.fixture
def analysed(monkeypatch):
    """Replaces the analysis; returns the songs it was asked for."""
    songs = []
    monkeypatch.setattr(analysis_pipeline, "run_song_analysis", lambda song: songs.append(song) or {})
    return songs


@pytest.fixture
def song_file(tmp_path):
    """Two seconds of a stereo tone at 22.05 kHz, with a name the API would refuse."""
    path = tmp_path / "My: Song?.wav"
    tone = 0.3 * np.sin(2 * np.pi * 220 * np.arange(2 * 22050) / 22050)
    sf.write(str(path), np.column_stack([tone, tone]), 22050)
    return path


def _add(*args) -> int:
    args = remixmate_cli.build_parser().parse_args(["add", *map(str, args)])
    return args.func(args)


def test_an_added_song_loads_and_is_listed(library, analysed, song_file, monkeypatch, capsys):
    from fastapi.testclient import TestClient

    from scripts.api import main as api
    from scripts.api.routers import library as library_routes

    assert _add(song_file) == 0
    assert "My Song" in capsys.readouterr().out
    info = sf.info(str(library / "My Song" / "full.wav"))
    assert (info.samplerate, info.channels) == (SR, 1)
    audio, sr = load_source_audio("My Song")
    assert sr == SR and len(audio) == pytest.approx(2 * SR, abs=10)
    licence = load_license(library / "My Song")
    assert (licence.license_type, licence.source) == (LicenseType.UNKNOWN, "local")
    assert local_ingest.get_library_manager().song_info("My Song").source == "local"
    assert analysed == ["My Song"]

    monkeypatch.delenv("REMIXMATE_AUTH_ENABLED", raising=False)
    monkeypatch.setattr(library_routes, "LIBRARY_DIR", library)
    listed = TestClient(api.app).get("/library").json()["songs"]
    assert [s["name"] for s in listed] == ["My Song"]


def test_a_song_is_never_overwritten(library, analysed, song_file):
    assert _add(song_file, "--name", "Tone") == 0
    before = (library / "Tone" / "full.wav").read_bytes()
    with pytest.raises(ValueError, match="Tone.*already.*--name"):
        _add(song_file, "--name", "Tone")
    assert (library / "Tone" / "full.wav").read_bytes() == before
    assert analysed == ["Tone"]


def test_what_cannot_be_added_leaves_nothing_behind(library, analysed, song_file, tmp_path, monkeypatch):
    text, silent = tmp_path / "notes.wav", tmp_path / "silent.wav"
    text.write_text("not audio")
    sf.write(str(silent), np.zeros(SR), SR)
    for args, reason in (((text,), "audio file"), ((silent,), "silent"), ((tmp_path / "gone.wav",), "no such file"),
                         ((song_file, "--name", "../.."), "name")):
        with pytest.raises(ValueError, match=reason):
            _add(*args)

    monkeypatch.setenv("REMIXMATE_LICENSE_ENFORCE", "1")    # the hosted catalogue takes known licences only
    with pytest.raises(ValueError, match="licence"):
        _add(song_file)
    assert not library.exists() and analysed == []


def test_split_keeps_the_whole_song_beside_the_stems(library, analysed, song_file, monkeypatch):
    def split(name, enhance):
        assert enhance is False
        for stem in ("vocals", "drums", "bass", "other"):
            sf.write(str(paths.song_dir(name) / f"{stem}.wav"), np.zeros(SR), SR)
        return stems.StemResult(song=name, success=True)

    monkeypatch.setattr(stems, "separate_song_stems", split)
    assert _add(song_file, "--split") == 0
    assert {p.name for p in (library / "My Song").iterdir()} >= {
        "full.wav", "vocals.wav", "drums.wav", "bass.wav", "other.wav"}
    assert local_ingest.get_library_manager().song_info("My Song").stems_available


def test_a_later_failure_keeps_the_song_and_says_so(library, song_file, monkeypatch, capsys):
    def no_beats(song):
        raise ValueError("no beats detected")

    monkeypatch.setattr(stems, "separate_song_stems",
                        lambda name, enhance: stems.StemResult(song=name, success=False, error="no model"))
    monkeypatch.setattr(analysis_pipeline, "run_song_analysis", no_beats)
    assert _add(song_file, "--split") == 1
    shown = capsys.readouterr().out
    assert "My Song" in shown and "no model" in shown and "no beats detected" in shown
    assert load_source_audio("My Song")[0].size
    assert local_ingest.get_library_manager().song_info("My Song") is not None


@pytest.mark.dj_analysis
def test_an_added_song_is_analysed(library, tmp_path, monkeypatch):
    from scripts.core import music_index
    from scripts.core.beat_synth import render_beat

    monkeypatch.setattr(music_index, "LIBRARY_DIR", library)
    path = tmp_path / "Beat.wav"
    sf.write(str(path), render_beat(124.0, genre="house", bars=16, sr=SR, intensity=1.0, build_up=False), SR)
    assert _add(path) == 0
    assert analysis_pipeline.has_analysis(library / "Beat")
