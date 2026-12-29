"""
tests/test_bridge_report.py: `remixmate bridge` writes numbers any program can read.

NaN and -Infinity are not JSON: Python writes and reads them, a browser, jq and
most other readers refuse the whole file.
"""

import json
import re

import numpy as np
import pytest
import soundfile as sf

from scripts import remixmate_cli
from scripts.core import paths, python_bridge
from scripts.core.library import LibraryManager

SR = 44100


def _strict(text: str):
    def refuse(constant):
        raise AssertionError(f"{constant} is not JSON")
    return json.loads(text, parse_constant=refuse)


@pytest.mark.dj_analysis
def test_a_metric_that_cannot_be_measured_is_left_open(tmp_path, monkeypatch, capsys):
    library = tmp_path / "library"
    monkeypatch.setattr(paths, "LIBRARY_DIR", library)
    monkeypatch.setattr(python_bridge, "get_library_manager", lambda: LibraryManager(library_dir=library))
    t = np.arange(6 * SR) / SR
    tone = 0.3 * np.sin(2 * np.pi * 220 * t) * (1 - (2 * t) % 1)
    for song, stem, audio in (("Quiet", "vocals", np.zeros(len(t))),       # no voice to compare the mix with
                              ("Low", "other", -tone)):                    # the mix averages below zero
        (library / song).mkdir(parents=True)
        sf.write(str(library / song / f"{stem}.wav"), audio, SR)

    args = remixmate_cli.build_parser().parse_args(
        ["bridge", "--base", "Quiet", "--match", "Low", "--out-dir", str(tmp_path / "out")])
    assert args.func(args) == 0
    shown = capsys.readouterr().out

    (report,) = (tmp_path / "out").glob("remix_report_*.json")
    metrics = _strict(report.read_text())["quality_metrics"]
    assert metrics["quality"]["si_sdr"] is None
    assert metrics["loudness"]["dynamic_range_db"] is None
    assert metrics["loudness"]["true_peak_db"] < 0.0            # what can be measured still is
    assert "si_sdr: not available" in shown and "dynamic_range_db: not available" in shown
    assert not re.search(r": (nan|-?inf|None)\b", shown)


@pytest.mark.parametrize("bits", [16, 24, 32])
def test_the_saved_mix_is_as_loud_as_the_mix(tmp_path, bits):
    """At 24 bits, the default, the file was 256 times (48 dB) too quiet to hear."""
    from scripts.core.python_mixer import MixParameters, MixResult, PythonMixer
    mix = 0.5 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR).astype(np.float32)
    result = MixResult(mixed_audio=mix, sample_rate=SR, processing_time=0.0,
                       parameters_used=MixParameters(), quality_metrics={}, success=True)
    assert PythonMixer(SR, bits).save_mix(result, tmp_path / "mix.wav")
    saved, _ = sf.read(str(tmp_path / "mix.wav"), dtype="float32")
    np.testing.assert_allclose(saved, mix, atol=1e-4)


def test_the_cli_docs_name_only_options_it_has():
    parser = remixmate_cli.build_parser()
    for line in re.findall(r"^- remixmate (.+)$", remixmate_cli.__doc__, re.MULTILINE):
        parser.parse_args(re.sub(r'"[^"]*"', "X", line).split())
