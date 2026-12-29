"""
scripts/core/recommend.py — Fast BPM-based song recommendation engine.

Strategy
--------
An analysed song has a ``meta.json`` file with its tempo, key and energy, written
by the analysis pipeline. A song without one gets a tempo estimate from a
10-second clip, kept in memory for the life of the process; nothing here writes
to the library.

A first call estimates up to ``MAX_UNCACHED_PER_CALL`` songs (≈ 0.1–0.2 s each on
a modern laptop). Later calls are instant.

Usage::

    from scripts.core.recommend import get_recommendations
    from pathlib import Path

    recs = get_recommendations(
        source_dir=Path("library/Anyma - Explore"),
        library_dir=Path("library"),
        limit=5,
    )
    # [{"name": "...", "bpm": 128.0, "bpm_score": 0.97, "overall": 0.97}, ...]
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import librosa
import numpy as np

from scripts.core.audio_source import has_source_audio, load_source_audio
from scripts.core.music_intelligence import _camelot_move_analysis

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CACHE_FILE = "meta.json"
_CAMELOT_RE = re.compile(r"(1[0-2]|[1-9])[ABab]")

# Max number of *uncached* songs to process per call.
# Keeps worst-case latency under ~20–30 s on first cold call.
MAX_UNCACHED_PER_CALL = 120

# Early-exit: if we already have this many high-quality matches (score ≥ 0.7)
# from the cache, skip uncached songs entirely.
EARLY_EXIT_THRESHOLD = 10


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _quick_bpm(song_name: str, duration: float = 10.0, sr: int = 22050) -> Optional[float]:
    """
    Load a short clip (via audio_source) and estimate BPM.  Returns None on any failure.
    Using 10 s is enough for a reliable tempo estimate and loads in < 0.2 s.
    """
    try:
        audio, _ = load_source_audio(song_name, sr=sr, mono=True, duration=duration)
        tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
        bpm = float(np.atleast_1d(tempo)[0])
        return bpm if bpm > 0 else None
    except Exception as exc:
        log.debug("_quick_bpm failed for %s: %s", song_name, exc)
        return None


def _load_cache(song_dir: Path) -> Dict[str, Any]:
    """Read meta.json; return empty dict on failure."""
    try:
        cache_path = song_dir / _CACHE_FILE
        if cache_path.exists():
            return json.loads(cache_path.read_text())
    except Exception:
        pass
    return {}


# Tempo estimates for songs nobody analysed yet. Kept in memory: a
# recommendation request reads the shared library and must not write to it.
_quick_bpm_memo: Dict[Path, Optional[float]] = {}


def get_or_estimate_bpm(song_dir: Path) -> Optional[float]:
    """BPM of a song: the cached analysis if there is one, else a quick estimate."""
    data = _load_cache(song_dir)
    if data.get("bpm"):
        return float(data["bpm"])
    if song_dir not in _quick_bpm_memo:
        if not has_source_audio(song_dir.name):
            return None
        bpm = _quick_bpm(song_dir.name)
        _quick_bpm_memo[song_dir] = None if bpm is None else round(bpm, 1)
    return _quick_bpm_memo[song_dir]


# ---------------------------------------------------------------------------
# Compatibility scoring (multi-dimensional)
# ---------------------------------------------------------------------------
# Weights grounded in SetFlow algorithm and Kim et al. (ISMIR 2020) analysis
# of 1,557 real DJ mixes from 1001Tracklists. Full rationale in docs/DJ_THEORY.md §3.
#
#   harmonic_match   0.35  — Camelot Wheel distance (most important DJ constraint)
#   beat_alignment   0.25  — BPM proximity (86.1% of transitions < 5% stretch)
#   energy_smoothness 0.15 — Prevents jarring energy jumps between tracks
#   other/fallback   0.25  — Distributed across missing dimensions
#
# When camelot / energy data are absent (cold cache), the engine gracefully
# falls back to pure BPM scoring so performance is never blocked.

def _bpm_score(bpm_a: float, bpm_b: float) -> float:
    """
    Return a [0, 1] BPM compatibility score.

    Matches at 1×, 0.5×, and 2× speed (half/double-time) are all considered.
    Based on: Kim et al. (ISMIR 2020) — 86.1% of DJ transitions adjust
    tempo < 5%, making BPM proximity the primary mechanical constraint.

    ≥ 0.9  → excellent (will mix without noticeable pitch shifting)
    0.6–0.9 → good (gentle stretch / pitch-lock needed)
    0.3–0.6 → marginal (noticeable adjustment)
    < 0.3  → incompatible
    """
    if bpm_a <= 0 or bpm_b <= 0:
        return 0.0

    best = 0.0
    for ratio in (bpm_a / bpm_b, bpm_a / (bpm_b * 2), (bpm_a * 2) / bpm_b):
        if abs(ratio - 1.0) < 0.01:
            best = max(best, 1.0)
        elif 0.94 <= ratio <= 1.06:
            # Linear drop from 1.0 (0% diff) to 0.7 (6% diff)
            best = max(best, 1.0 - abs(ratio - 1.0) / 0.06 * 0.3)
        elif 0.90 <= ratio <= 1.10:
            # Linear drop from 0.7 (6% diff) to 0.1 (10% diff)
            best = max(best, 0.7 - (abs(ratio - 1.0) - 0.06) / 0.04 * 0.6)

    return round(best, 4)


def _camelot_score(camelot_a: str, camelot_b: str) -> Optional[float]:
    """
    Harmonic fit from two Camelot codes, 0 to 1; None when a key is unknown.

    The scores per move are in music_intelligence._camelot_move_analysis, shared
    with the transition score.
    """
    if not _CAMELOT_RE.fullmatch(camelot_a or "") or not _CAMELOT_RE.fullmatch(camelot_b or ""):
        return None
    return _camelot_move_analysis(camelot_a, camelot_b)[0]


def _energy_score(energy_a: float, energy_b: float) -> Optional[float]:
    """
    Return a [0, 1] energy smoothness score; None when an energy is missing.

    Penalises large energy gaps between consecutive tracks. Based on:
    DJ_THEORY.md §1 — energy arc management requires smooth steps (±1 level
    is Armin Van Buuren's documented pattern; large jumps disorient the crowd).

    Gap < 0.10 → near-perfect match
    Gap 0.10–0.30 → acceptable
    Gap > 0.50 → harsh jump
    """
    if energy_a < 0 or energy_b < 0:
        return None
    gap = abs(energy_a - energy_b)
    return round(float(np.clip(1.0 - gap * 2.0, 0.0, 1.0)), 4)


def _composite_score(
    bpm_score: float,
    camelot_score: Optional[float],
    energy_score: Optional[float],
) -> float:
    """
    Weighted composite compatibility score.

    Weights from SetFlow algorithm, validated against 1001Tracklists analysis:
      harmonic  35%  — Camelot (most important DJ constraint)
      BPM       25%  — Tempo proximity
      energy    15%  — Dynamics smoothness
      remainder 25%  — Split between harmonic and BPM

    A dimension with no data (None) counts as a middling 0.5, so a song nobody
    analysed never beats one that is known to fit.
    """
    harmonic = 0.5 if camelot_score is None else camelot_score
    energy   = 0.5 if energy_score  is None else energy_score
    return round(
        0.35 * harmonic
        + 0.25 * bpm_score
        + 0.15 * energy
        + 0.25 * (0.5 * harmonic + 0.5 * bpm_score),
        4,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_recommendations(
    source_dir: Path,
    library_dir: Path,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """
    Return the top ``limit`` songs from ``library_dir`` that are most BPM-
    compatible with the song at ``source_dir``.

    Algorithm
    ---------
    1. Get source BPM (cache-first).
    2. Scan library — separate songs with cached BPM vs uncached.
    3. Score all cached songs instantly (tempo, key and energy).
    4. Early-exit if we already have enough high-quality matches.
    5. Otherwise estimate the tempo of up to MAX_UNCACHED_PER_CALL more songs.
    6. Sort by overall score, return top N.

    Returns a list of dicts::

        [
            {
                "name":      "Anyma - Explore",
                "bpm":       128.0,
                "bpm_score": 0.972,
                "overall":   0.972,
            },
            ...
        ]
    """
    source_bpm   = get_or_estimate_bpm(source_dir)
    source_cache = _load_cache(source_dir)   # needed for harmonic + energy dims
    if source_bpm is None:
        log.warning("Could not determine BPM for source song: %s", source_dir.name)
        return []

    # Collect candidate directories (exclude source, require source audio)
    all_dirs = [
        d for d in library_dir.iterdir()
        if d.is_dir()
        and d.name != source_dir.name
        and has_source_audio(d.name)
    ]

    # Partition into cached vs uncached
    cached_dirs, uncached_dirs = [], []
    for d in all_dirs:
        cache = _load_cache(d)
        if "bpm" in cache:
            cached_dirs.append((d, float(cache["bpm"])))
        else:
            uncached_dirs.append(d)

    source_camelot     = source_cache.get("camelot", "")
    source_energy_mean = float(source_cache.get("energy_mean", -1.0))

    results: List[Dict[str, Any]] = []

    def _add(d: Path, bpm: float) -> None:
        cache = _load_cache(d)
        bpm_sc  = _bpm_score(source_bpm, bpm)
        cam_sc  = _camelot_score(source_camelot, cache.get("camelot", ""))
        eng_sc  = _energy_score(source_energy_mean, float(cache.get("energy_mean", -1.0)))
        if bpm_sc <= 0.0 and cam_sc is None:   # tempo out of reach, key unknown
            return
        results.append({
            "name":           d.name,
            "bpm":            round(bpm, 1),
            "bpm_score":      bpm_sc,
            "harmonic_score": cam_sc,
            "energy_score":   eng_sc,
            "camelot":        cache.get("camelot", ""),
            "overall":        _composite_score(bpm_sc, cam_sc, eng_sc),
        })

    # ── Phase 1: score cached songs (instant) ──────────────────────────────
    for d, bpm in cached_dirs:
        _add(d, bpm)

    # Early exit: if we already have plenty of good matches, skip cold songs
    high_quality = [r for r in results if r["overall"] >= 0.7]
    if len(high_quality) >= EARLY_EXIT_THRESHOLD:
        results.sort(key=lambda x: x["overall"], reverse=True)
        return results[:limit]

    # ── Phase 2: estimate the tempo of songs with no analysis ──────────────
    for d in uncached_dirs[:MAX_UNCACHED_PER_CALL]:
        bpm = get_or_estimate_bpm(d)
        if bpm is not None:
            _add(d, bpm)

    results.sort(key=lambda x: x["overall"], reverse=True)
    return results[:limit]


# ---------------------------------------------------------------------------
# Strict compatibility matches — full pair scorer over cached analyses
# ---------------------------------------------------------------------------

def _meta_from_cache(song_dir: Path):
    """Build a TrackMetadata from a song's cached meta.json, or None.

    Mirrors the cache path of POST /compatibility's _meta_for(): requires a
    cached bpm + camelot so every candidate is scored on real analysis data,
    never on empty defaults (the "57/100 of two empty objects" trap).
    """
    from scripts.core.track_metadata import TrackMetadata

    cache = _load_cache(song_dir)
    if not cache.get("bpm") or not cache.get("camelot"):
        return None
    return TrackMetadata(
        title=song_dir.name, artist="",
        bpm=float(cache["bpm"]),
        key=cache.get("key") or "",
        mode=cache.get("mode") or "",
        camelot=cache.get("camelot"),
        genres=[cache["genre"]] if cache.get("genre") else [],
        energy=float(cache["energy_mean"]) if cache.get("energy_mean") is not None else 0.5,
        vocal_density=float(cache.get("vocal_density") or 0.0),
        vocal_mean_pitch_hz=float(cache.get("vocal_mean_pitch_hz") or 0.0),
        vocal_voiced_fraction=float(cache.get("vocal_voiced_fraction") or 0.0),
        spectral_centroid_hz=float(cache.get("spectral_centroid_hz") or 0.0),
    )


def top_compatibility_matches(
    source_dir: Path,
    library_dir: Path,
    min_score: float = 85.0,
    limit: int = 50,
) -> Dict[str, Any]:
    """Rank every analyzed library song against ``source_dir`` by the full
    compatibility scorer (key/BPM/energy/genre/timbre/vocal-clash — the same
    one behind POST /compatibility), keeping only matches at or above
    ``min_score`` (0–100 scale), sorted best-first.

    Only songs with cached analysis are scored (instant — no audio decode);
    unanalyzed songs are counted in ``skipped_unanalyzed`` so callers can
    surface "run analyze-missing to widen the pool".
    """
    from scripts.core.track_metadata import MetadataClient

    meta_src = _meta_from_cache(source_dir)
    if meta_src is None:
        return {"matches": [], "scored": 0, "skipped_unanalyzed": 0,
                "error": f"'{source_dir.name}' has no cached analysis — analyze it first"}

    client = MetadataClient()
    matches: List[Dict[str, Any]] = []
    scored = 0
    skipped = 0
    for d in library_dir.iterdir():
        if not d.is_dir() or d.name == source_dir.name:
            continue
        meta = _meta_from_cache(d)
        if meta is None:
            skipped += 1
            continue
        s = client.compatibility_score(meta_src, meta)
        scored += 1
        pct = round(float(s.get("overall", 0.0)) * 100.0, 1)
        if pct < min_score:
            continue
        matches.append({
            "name":       d.name,
            "score":      pct,
            "key_score":  round(float(s.get("key_score", 0.0)), 3),
            "bpm_score":  round(float(s.get("bpm_score", 0.0)), 3),
            "energy_score": round(float(s.get("energy_score", 0.0)), 3),
            "bpm":        meta.bpm,
            "camelot":    meta.camelot,
            "key_info":   s.get("key_info"),
        })
    matches.sort(key=lambda m: m["score"], reverse=True)
    return {
        "matches": matches[:limit],
        "scored": scored,
        "skipped_unanalyzed": skipped,
    }
