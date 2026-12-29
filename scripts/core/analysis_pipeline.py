"""
scripts/core/analysis_pipeline.py — Shared "analyze one song" pipeline.

Extracted from scripts/api/task_modules/analysis.py:task_analyze so the same
logic can run two ways:
  1. On demand, via POST /analyze (task_analyze wraps this with job progress).
  2. Automatically at the end of operator catalogue ingest (scripts/download.py
     calls this directly when auto_analyze=True), so a song is fully
     remix-ready — stems split AND analyzed — the moment it lands in the
     library, with no separate manual "Analyze" step.

Writes BOTH cache files so every consumer in the codebase is satisfied:
  - meta.json     — bpm/genre/key cache read by recommend.py / music_index.py
  - analysis.json — phrase boundaries + bpm read by cue_export.py / the
                    /library/{name}/export-cues route (previously NEVER
                    written by anything, so cue export silently fell back
                    to "no analysis" for every song — fixed here as a
                    direct side effect of centralizing this logic).
"""

from typing import Any, Callable, Dict, Optional

from scripts.core.logging_utils import get_logger
from scripts.core.paths import song_dir

_log = get_logger(__name__)

ProgressCB = Optional[Callable[[float, str], None]]


# Genre, tempo, key and energy come from the first two minutes, which keeps an
# analysis short. Length and phrase boundaries come from the whole file.
_ANALYSIS_SECONDS = 120.0


def has_analysis(song_d) -> bool:
    """
    True if a song has been through the REAL run_song_analysis() pipeline —
    not just music_index.py's lightweight upsert_song()/_quick_features()
    fallback, which writes its own partial meta.json (bpm/key/mode/energy/
    danceability/spectral_centroid_hz/vocal_density/chroma_vector) to build
    a search vector for un-indexed songs, but deliberately never computes
    camelot, genre, or analysis.json.

    Checking bpm alone used to be the only test here, but _quick_features()
    also sets bpm — so any song the index quietly upserted during stem
    separation (task_initialize_library calls _index_upsert() right after
    Demucs, long before any genre/key analysis runs) was permanently
    misreported as "fully analyzed" on Library Atlas / processing-status,
    forever missing camelot/genre/duration with no way to re-trigger
    analysis (it never showed up in the "missing" bucket).

    analysis.json is written ONLY by run_song_analysis(), so requiring it
    too is the authoritative signal that real analysis actually ran.
    """
    meta_path = song_d / "meta.json"
    analysis_path = song_d / "analysis.json"
    if not meta_path.exists() or not analysis_path.exists():
        return False
    try:
        import json
        meta = json.loads(meta_path.read_text())
        return "bpm" in meta and meta.get("bpm") is not None
    except Exception:
        return False


def run_song_analysis(
    song: str,
    key_profile: str = "auto",
    progress_cb: ProgressCB = None,
) -> Dict[str, Any]:
    """
    Run genre + structure analysis for a library song and persist the
    results to meta.json and analysis.json. Returns the same result dict
    shape POST /analyze has always returned.

    Reads the same source a render does (audio_source.load_source_audio):
    full.wav, then full_enhanced.wav, then the sum of the Demucs stems, since
    prune_on_download removes full.wav by default right after stems are
    produced. Raises FileNotFoundError only if the song has none of them
    (i.e. it isn't really in the library — call this after a download/stem
    job has completed).

    When meta.json or analysis.json cannot be written (a read-only library)
    the result carries the reason under ``save_error``: the caller decides
    whether an analysis that will be forgotten is a failure.
    """
    from scripts.core.audio_source import load_source_audio
    from scripts.core.dj_analysis import analyze_structure, find_phrase_boundaries
    from scripts.core.genre import detect_genre
    from scripts.core.recommend import _load_cache

    def _progress(frac: float, msg: str) -> None:
        if progress_cb:
            progress_cb(frac, msg)

    _progress(0.1, "Loading audio…")

    sr = 44100
    full, _ = load_source_audio(song, sr=sr)
    duration = round(len(full) / sr, 1)
    audio = full[: int(_ANALYSIS_SECONDS * sr)]

    _progress(0.4, "Detecting genre…")
    genre = detect_genre(audio, sr)

    _progress(0.7, "Analysing structure…")
    struct = analyze_structure(audio, sr, key_profile=key_profile, stems_dir=song_dir(song))

    # Phrase boundaries past the analysed window need the whole song's beats
    if len(full) > len(audio):
        phrase_boundaries = find_phrase_boundaries(full, sr)
    else:
        phrase_boundaries = struct.phrase_boundaries
    del full

    # ── Persist full music intelligence fields to meta.json for RAG index ──
    save_error = ""
    try:
        import json as _json
        _meta_path = song_dir(song) / "meta.json"
        _meta = _load_cache(song_dir(song))
        # SongStructure has no beat_strength / tempo_stability / chroma_vector
        # fields; take them from the structure when set, else from its
        # music_vector (whose chroma_vector is the mean chroma_cqt). A chroma
        # that is not 12 bins or is all zeros (the failure fallback) is omitted.
        _mv = getattr(struct, "music_vector", None)
        _bs = getattr(struct, "beat_strength", getattr(_mv, "beat_strength", None))
        _ts = getattr(struct, "tempo_stability", getattr(_mv, "tempo_stability", None))
        _chroma = getattr(struct, "chroma_vector", getattr(_mv, "chroma_vector", None))
        if _chroma is not None:
            _chroma = [float(x) for x in _chroma]
        if _chroma is not None and (len(_chroma) != 12 or not any(_chroma)):
            _chroma = None
        _meta.update({
            "bpm":                   round(struct.bpm, 1),
            "genre":                 genre.genre,
            "key":                   struct.key_name,
            "mode":                  struct.mode,
            "camelot":               struct.camelot,
            "energy_mean":           round(struct.energy_mean, 4)     if hasattr(struct, "energy_mean") else None,
            "energy_std":            round(struct.energy_std,  4)     if hasattr(struct, "energy_std")  else None,
            "danceability":          round(struct.danceability, 4)    if hasattr(struct, "danceability") else None,
            "beat_strength":         round(float(_bs), 4)             if _bs is not None else None,
            "tempo_stability":       round(float(_ts), 4)             if _ts is not None else None,
            "vocal_density":         round(struct.vocal_density, 4)   if hasattr(struct, "vocal_density") else None,
            "vocal_mean_pitch_hz":   round(struct.vocal_mean_pitch_hz, 2)   if getattr(struct, "vocal_mean_pitch_hz", 0.0) else None,
            "vocal_voiced_fraction": round(struct.vocal_voiced_fraction, 4) if getattr(struct, "vocal_voiced_fraction", 0.0) else None,
            "spectral_centroid_hz":  round(struct.spectral_centroid_hz, 1) if hasattr(struct, "spectral_centroid_hz") else None,
            "chroma_vector":         _chroma,
            "duration":              duration,
            "drop_position":         round(struct.drop_position, 1)  if struct.drop_position is not None else None,
        })
        _meta = {k: v for k, v in _meta.items() if v is not None}
        _meta_path.write_text(_json.dumps(_meta))
    except Exception as exc:
        save_error = f"meta.json: {exc}"
        _log.warning(f"Failed to write meta.json for '{song}': {exc}")

    # ── Persist analysis.json for cue_export.py / export-cues route ───────────
    try:
        import json as _json
        analysis_doc = {
            "bpm":                round(struct.bpm, 1),
            "phrase_boundaries":  [round(float(t), 2) for t in phrase_boundaries],
            "sections":           [
                {"type": s.type, "start_time": round(s.start_time, 2), "end_time": round(s.end_time, 2)}
                for s in struct.sections
            ],
            "duration":           duration,
            "key":                struct.key_name,
            "camelot":            struct.camelot,
        }
        (song_dir(song) / "analysis.json").write_text(_json.dumps(analysis_doc))
    except Exception as exc:
        save_error = save_error or f"analysis.json: {exc}"
        _log.warning(f"Failed to write analysis.json for '{song}': {exc}")

    # ── Upsert into RAG music index ────────────────────────────────────────
    try:
        from scripts.core.music_index import get_index
        get_index().upsert_song(song)
    except Exception as exc:
        _log.warning(f"music_index.upsert_song('{song}') failed (non-critical): {exc}")

    result: Dict[str, Any] = {
        "song":       song,
        "genre":      genre.genre,
        "confidence": round(genre.confidence, 3),
        "runner_up":  genre.runner_up,
        "bpm":        round(struct.bpm, 1),
        "total_bars": struct.total_bars,
        "duration":   duration,
        "sections":   [
            {
                "type":       s.type,
                "start_bar":  s.start_bar,
                "end_bar":    s.end_bar,
                "start_time": round(s.start_time, 2),
                "end_time":   round(s.end_time, 2),
            }
            for s in struct.sections
        ],
    }

    if save_error:
        result["save_error"] = save_error

    if struct.key_name:
        result["key"]              = struct.key_name
        result["mode"]             = struct.mode
        result["camelot"]          = struct.camelot
        result["key_confidence"]   = round(struct.key_confidence, 3)
        result["danceability"]     = round(struct.danceability, 3)
        result["vocal_density"]    = round(struct.vocal_density, 3)
        if getattr(struct, "vocal_voiced_fraction", 0.0):
            result["vocal_mean_pitch_hz"]   = round(struct.vocal_mean_pitch_hz, 2)
            result["vocal_voiced_fraction"] = round(struct.vocal_voiced_fraction, 4)
        result["spectral_centroid_hz"] = round(struct.spectral_centroid_hz, 1)
        result["chord_sequence"]   = struct.chord_sequence
        if struct.drop_position is not None:
            result["drop_position_sec"] = round(struct.drop_position, 1)

    _progress(1.0, "Analysis complete")
    return result
