"""
tests/test_demo.py: the demo command in the README works from start to finish.

The whole runs use their own process because scripts/demo.py chooses the app's
folders before the first import from scripts. Everything is written to a
temporary folder.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from scripts import demo
from scripts.core import paths

ROOT = Path(__file__).resolve().parent.parent
SR = 44100


def _tone(path: Path, hz: float, seconds: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * SR)) / SR
    sf.write(str(path), 0.3 * np.sin(2 * np.pi * hz * t), SR)
    return path


@pytest.mark.dj_analysis
def test_demo_mixes_the_sample_songs_and_passes_its_checks(tmp_path):
    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "demo.py"), "--out", str(tmp_path)],
        capture_output=True, text=True, timeout=600, cwd=ROOT,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "All checks passed" in run.stdout
    assert "Worth knowing" not in run.stdout      # the two sample songs fit each other
    for name in ("mix.wav", "plain_fade.wav", "mix.svg", "beat_offset.svg"):
        assert (tmp_path / name).stat().st_size > 0


@pytest.mark.dj_analysis
def test_the_demo_warns_when_its_own_beat_check_fails(tmp_path):
    """With 0.48 s of silence before song B the beat tracker was half a beat off (MX-69).
    The mix may be right or wrong here; what must not happen is wrong and silent."""
    run = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "demo.py"), "--silence", "0.48", "--out", str(tmp_path)],
        capture_output=True, text=True, timeout=600, cwd=ROOT,
    )
    passed = "All checks passed" in run.stdout
    assert passed or "CHECKS FAILED" in run.stdout, run.stdout + run.stderr
    assert run.returncode == (0 if passed else 1)
    assert ("half a beat apart" in run.stdout) != passed, run.stdout


def test_the_silence_belongs_to_the_sample_songs(tmp_path, capsys, run_main):
    song = _tone(tmp_path / "song.wav", 220)
    for args, reason in ((["--silence", "1", song, song], "sample songs"), (["--silence", "-1"], "0 to 10")):
        with pytest.raises(SystemExit) as stop:
            run_main(*args)
        assert stop.value.code == 2
        assert reason in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Your own songs
# ---------------------------------------------------------------------------

@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LIBRARY_DIR", tmp_path / "library")
    return tmp_path / "library"


@pytest.fixture
def run_main(library, tmp_path, monkeypatch):
    """The demo command in this process, on the temporary library."""
    monkeypatch.setattr(demo, "use_folder", lambda out: None)
    monkeypatch.setattr(demo.logging, "disable", lambda level: None)

    def _run(*args):
        monkeypatch.setattr(sys, "argv", ["demo.py", *map(str, args), "--out", str(tmp_path / "out")])
        return demo.main()

    return _run


def test_two_files_with_the_same_name_stay_two_songs(library, tmp_path):
    first = demo.add_own_song(_tone(tmp_path / "x" / "song.wav", 220), split=False)
    second = demo.add_own_song(_tone(tmp_path / "y" / "song.wav", 440), split=False)
    assert first != second
    a, b = (sf.read(str(library / name / "full.wav"))[0] for name in (first, second))
    assert not np.allclose(a, b)


def test_a_changed_file_is_a_new_song(library, tmp_path):
    path = tmp_path / "song.wav"
    before = demo.add_own_song(_tone(path, 220), split=False)
    again = demo.add_own_song(path, split=False)
    after = demo.add_own_song(_tone(path, 440), split=False)
    assert before == again != after


def test_every_file_name_gives_a_usable_song_name(library, tmp_path):
    for stem in ("___", "a" * 200):
        name = demo.add_own_song(_tone(tmp_path / f"{stem}.wav", 220), split=False)
        assert paths.SONG_NAME_RE.fullmatch(name)
        assert (library / name / "full.wav").parent.parent == library


def test_a_run_without_split_finds_no_stems_of_a_split_run(library, tmp_path, monkeypatch):
    from scripts.core import stems

    def split(name, enhance):
        sf.write(str(paths.song_dir(name) / "drums.wav"), np.zeros(SR), SR)
        return stems.StemResult(song=name, success=True)

    monkeypatch.setattr(stems, "separate_song_stems", split)
    path = _tone(tmp_path / "song.wav", 220)
    with_stems = demo.add_own_song(path, split=True)
    without = demo.add_own_song(path, split=False)
    assert with_stems == f"{without}-split"
    assert [p.name for p in (library / without).iterdir()] == ["full.wav"]


def test_the_printout_names_the_users_file(library, tmp_path, monkeypatch, capsys, run_main):
    files = [_tone(tmp_path / d / "My Song.wav", hz) for d, hz in (("x", 220), ("y", 440))]
    side = {"bpm": 120.0, "key": "A minor", "camelot": "8A"}
    res = {f"{k}_{s}": v for s in "ab" for k, v in side.items()} | {
        "transition_bars": 8, "transition_sec": 16.0, "stem_blend": False, "tempo_ratio": 1.0, "pitch_shift": 0,
        "timeline": {"overlap_start_s": 0.2, "overlap_end_s": 0.6, "bass_swap_s": 0.4}}

    def render(a, b, bars):
        return res | {"song_a": a, "song_b": b, "output": str(library / a / "full.wav"),
                      "warnings": [f"The tempo of {b} is not steady."]}

    monkeypatch.setattr(demo, "render", render)
    assert run_main(*files) == 0
    shown = capsys.readouterr().out
    assert shown.count("My Song.wav") == 3
    assert "Worth knowing\n  The tempo of My Song.wav is not steady." in shown
    assert not any(folder.name in shown for folder in library.iterdir())


def _one_line(capsys, path: Path) -> str:
    """The refusal: one line on stderr that names the file as the user typed it."""
    err = capsys.readouterr().err.strip()
    assert err.count("\n") == 0 and str(path) in err, err
    return err


def test_a_file_that_is_not_audio_is_refused(library, tmp_path, capsys, run_main):
    bad = tmp_path / "notes.wav"
    bad.write_text("this is not a song")
    assert run_main(_tone(tmp_path / "song.wav", 220), bad) == 2
    assert "audio" in _one_line(capsys, bad)


def test_a_silent_or_empty_file_is_refused(library, tmp_path, capsys, run_main):
    for samples in (SR, 0):
        quiet = tmp_path / f"quiet{samples}.wav"
        sf.write(str(quiet), np.zeros(samples), SR)
        assert run_main(quiet, _tone(tmp_path / "song.wav", 220)) == 2
        assert "silent" in _one_line(capsys, quiet)


@pytest.mark.dj_analysis
def test_a_song_shorter_than_the_overlap_is_refused(library, tmp_path, capsys, run_main):
    from scripts.core.beat_synth import render_beat

    long, short = tmp_path / "long.wav", tmp_path / "short.wav"
    drums = render_beat(120.0, genre="house", bars=16, sr=SR, intensity=1.0, build_up=False)
    sf.write(str(long), drums, SR)
    sf.write(str(short), drums[: 3 * SR], SR)
    assert run_main(long, short) == 2
    assert "bar" in _one_line(capsys, short)


@pytest.mark.parametrize("bars", ["3", "0", "12", "72"])
def test_a_bar_count_the_engine_would_change_is_refused(library, tmp_path, monkeypatch, capsys, run_main, bars):
    monkeypatch.setattr(demo, "render", lambda *a: pytest.fail("the mix was started"))
    song = _tone(tmp_path / "song.wav", 220)
    with pytest.raises(SystemExit) as stop:
        run_main("--bars", bars, song, song)
    assert stop.value.code == 2
    assert "multiple of 8" in capsys.readouterr().err
