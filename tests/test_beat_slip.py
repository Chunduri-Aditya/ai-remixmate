"""
tests/test_beat_slip.py: the demo proves one case, so here are others.

The demo's two songs, with bass and melody and not only a click, and another
silence before song B's first beat. Every mix is rendered and measured against the
true beat. The beat tracker is half a beat off in some of them (MX-69): then the
warning has to be there. Where the mix is on the beat, it must not be. The same for
a fast song whose speed is heard wrong.
"""

import pytest

from scripts import demo

pytestmark = pytest.mark.dj_analysis


@pytest.fixture(scope="module")
def song_a():
    from scripts.benchmarks.beat_slip import analyse

    audio = sum(demo.make_song(**demo.SAMPLES["Sample A"]).values())
    return audio, analyse(audio)


@pytest.mark.parametrize("silence", [1.10, 0.25, 0.48, 0.0])       # the first is the demo's own
def test_a_mix_is_on_the_beat_or_carries_the_warning(song_a, silence):
    from scripts.benchmarks.beat_slip import one_silence

    got = one_silence(*song_a, silence)
    on_the_beat = got["worst_ms"] < 40.0       # the limit of the demo's own check
    assert bool(got["warnings"]) != on_the_beat, got


def test_a_fast_song_heard_at_the_wrong_speed_is_named():
    """A made up drum and bass song. The beat tracker heard it as 116.8; a better one
    may hear 174, and then there is nothing to say."""
    from scripts.benchmarks.beat_slip import CHORDS, analyse, heard_octave, make_song
    from scripts.core.dj_analysis import speed_warnings

    audio, _, _ = make_song("dnb", 174.0, 56, CHORDS[3], 0.35, 0, "off the beat", (16, 40), (0, 48))
    heard = analyse(audio)
    said = speed_warnings(["Fast"], [heard], [audio], demo.SR)
    assert bool(said) != bool(heard_octave(heard.bpm, 174.0)), (heard.bpm, said)
