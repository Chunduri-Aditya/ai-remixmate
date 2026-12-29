"""
scripts/core/local_ingest.py: put one of the user's own audio files in the library.

Behind `remixmate add FILE`. Local use only: a file from a disk brings no licence,
so the hosted catalogue (REMIXMATE_LICENSE_ENFORCE=1) refuses it. Catalogue
tracks come in through scripts/download.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import soundfile as sf

from scripts.core.audio_source import decode_song_file
from scripts.core.library import get_library_manager
from scripts.core.license import classify_license, license_enforce_enabled, save_license
from scripts.core.paths import sanitize_song_name, song_dir

_SR = 44100


def add_song(path: Path, name: Optional[str] = None, split: bool = False) -> Tuple[str, List[str]]:
    """
    Copy `path` to library/<name>/full.wav (mono, 44.1 kHz) and analyse it. With
    `split`, Demucs also separates it into stems; full.wav stays either way.

    Returns the library name and what went wrong after the song was stored, if
    anything did: the song is kept then. Raises ValueError, before anything is
    written, for a file or a name that cannot be used. An existing song is never
    overwritten.
    """
    if license_enforce_enabled():
        raise ValueError("this library takes only songs with a known open licence "
                         "(REMIXMATE_LICENSE_ENFORCE is set), and a local file has none")
    if not path.is_file():
        raise ValueError(f"no such file: {path}")
    song = sanitize_song_name(path.stem if name is None else name)
    if not song:
        raise ValueError("the song needs a name with letters or numbers, give one with --name")
    folder = song_dir(song)
    if folder.exists():
        raise ValueError(f"'{song}' is already in the library, give another name with --name")
    audio = decode_song_file(path, _SR)

    folder.mkdir(parents=True)
    sf.write(str(folder / "full.wav"), audio, _SR, subtype="PCM_16")
    save_license(folder, classify_license("local"))

    problems: List[str] = []
    if split:
        from scripts.core.stems import separate_song_stems

        result = separate_song_stems(song, enhance=False)
        if not result.success:
            problems.append(f"it could not be split into instruments: {result.error}")
    try:
        from scripts.core.analysis_pipeline import run_song_analysis

        error = run_song_analysis(song).get("save_error")
    except Exception as exc:
        error = str(exc)
    if error:
        problems.append(f"it could not be analysed: {error}")
    get_library_manager().register(song, source="local")
    return song, problems
