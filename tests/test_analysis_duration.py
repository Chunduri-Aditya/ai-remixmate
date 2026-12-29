"""
tests/test_analysis_duration.py: the cached duration is the length of the file.

Analysis reads only the first 120 s of a song. analysis.json used to store the
length of that clip, so every longer song showed as 2:00 in the library.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from scripts.core import dj_analysis, music_index, paths
from scripts.core.analysis_pipeline import run_song_analysis
from scripts.core.dj_analysis import SongStructure

SR = 22050
SECONDS = 150.0


@pytest.mark.parametrize("files", [("full.wav",), ("vocals.wav", "drums.wav")])
def test_cached_duration_is_the_file_duration(tmp_path, monkeypatch, files):
    monkeypatch.setattr(paths, "LIBRARY_DIR", tmp_path)
    # Stand in for the slow analysis: like the real one, it reports the clip it was given.
    monkeypatch.setattr(dj_analysis, "analyze_structure",
                        lambda audio, sr, **_: SongStructure(bpm=120.0, duration=len(audio) / sr))
    monkeypatch.setattr(music_index, "get_index", lambda: (_ for _ in ()).throw(RuntimeError("off")))
    (tmp_path / "Long Song").mkdir()
    for name in files:
        noise = np.random.default_rng(0).normal(0.0, 0.1, int(SECONDS * SR)).astype(np.float32)
        sf.write(str(tmp_path / "Long Song" / name), noise, SR)

    result = run_song_analysis("Long Song")

    cached = json.loads((tmp_path / "Long Song" / "analysis.json").read_text())
    assert cached["duration"] == pytest.approx(SECONDS, abs=0.1)
    assert result["duration"] == pytest.approx(SECONDS, abs=0.1)
