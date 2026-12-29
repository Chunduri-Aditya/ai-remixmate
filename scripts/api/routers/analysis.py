"""
scripts/api/routers/analysis.py — Music analysis and recommendation endpoints.

POST /compatibility                    — instant Camelot + BPM check
GET  /compatibility/matches/{name}     — ranked compatible-songs list (cached analyses only)
POST /analyze                          — genre + structure analysis (queued job)
GET  /analysis/v1/{name}/structure     — versioned bars/beats/segments/per-phrase-key structure
GET  /recommend/{name}                 — top compatible songs for a track
GET  /library/similar/{name}           — RAG vector similarity search
GET  /library/crate-search             — CLAP 512-D semantic similarity search
GET  /index/stats                      — RAG index statistics
POST /index/rebuild                    — rebuild RAG index (queued job)
POST /library/build-clap-index         — build / update CLAP embedding index (queued job)
"""

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query

from scripts.api import jobs as job_store
from scripts.api.auth import require_operator
from scripts.api.routers._helpers import _check_job_cap, _require_song
from scripts.api.schemas import (
    AnalyzeRequest,
    BeatInfo,
    CompatibilityRequest,
    CompatibilityResult,
    JobResponse,
    JobType,
    KeyProfile,
    KeySegmentInfo,
    SectionInfo,
    StructureV1Response,
)
from scripts.api.tasks import task_analyze, task_rebuild_index
from scripts.core.logging_utils import get_logger
from scripts.core.paths import LIBRARY_DIR, SONG_NAME_RE

_log = get_logger(__name__)

router = APIRouter()


@router.post("/compatibility", response_model=CompatibilityResult, tags=["analysis"])
def check_compatibility(req: CompatibilityRequest):
    """
    Instant Camelot + BPM compatibility check.

    Order of preference per song:
      1. Cached analysis (meta.json, written by POST /analyze or an
         auto-analyzed download) — fast, no audio decode.
      2. Live analysis on whatever audio exists in the library — full.wav
         if present, or the Demucs stems summed back together if it was
         already pruned (prune_on_download deletes full.wav by default,
         right after stems are produced, which is the common case).
      3. External metadata API (getsongbpm/last.fm), only for songs that
         aren't in the local library at all.

    Previously this only checked full.wav, which prune_on_download deletes
    almost immediately — so virtually every library song fell through to
    the external API. With no API key configured by default, that returns
    an all-defaults TrackMetadata (bpm=0.0, camelot=None), and the score
    computed from two of those looks like a real result (e.g. "57/100")
    while actually being a comparison of two empty objects.
    """
    from scripts.core.analysis_pipeline import has_analysis, run_song_analysis
    from scripts.core.track_metadata import MetadataClient, TrackMetadata

    # Shape-only validation. Unlike every other song-taking endpoint this one
    # accepts songs that aren't in the library (step 3 below is a deliberate
    # external lookup for a free-text search query), so _require_song's
    # existence check would delete that feature. The allowlist regex and the
    # Path().name check are what actually matter here: they reject the
    # traversal-shaped names this endpoint used to wave through with a 200.
    # NB: ".." clears both the regex (dots are in the allowlist) and the
    # Path().name check (pathlib reports ".." as its own final component), so
    # the confinement check below is load-bearing, not belt-and-braces. It is
    # _require_song's layer 3 without the existence requirement.
    _library_root = str(LIBRARY_DIR.resolve())
    for _field, _value in (("song_a", req.song_a), ("song_b", req.song_b)):
        if (
            not SONG_NAME_RE.match(_value)
            or Path(_value).name != _value
            or not str((LIBRARY_DIR / _value).resolve()).startswith(_library_root)
        ):
            raise HTTPException(status_code=400, detail=f"Invalid song name in '{_field}'")

    client = MetadataClient()

    def _meta_for(name: str, artist: str) -> tuple[TrackMetadata, Optional[str]]:
        d = LIBRARY_DIR / name
        if d.exists():
            # 1. Cached analysis — fast path.
            if has_analysis(d):
                try:
                    import json as _json
                    cached = _json.loads((d / "meta.json").read_text())
                    meta = TrackMetadata(
                        title=name, artist=artist,
                        bpm=float(cached.get("bpm") or 0.0),
                        key=cached.get("key") or "",
                        mode=cached.get("mode") or "",
                        camelot=cached.get("camelot"),
                        genres=[cached["genre"]] if cached.get("genre") else [],
                        # energy_mean/vocal_density/spectral_centroid_hz are
                        # written to meta.json by run_song_analysis() but were
                        # never read back here — energy defaulted to 0.5 for
                        # every library song, silently making energy_score
                        # compare 0.5-vs-0.5 (always 1.0) for any pair, and
                        # genre_proximity/timbral_similarity/vocal_clash_penalty
                        # had no data to work with at all. Fixed alongside
                        # wiring those three into compatibility_score()
                        # (REMIX_QUALITY_INSIGHTS.md finding #1).
                        energy=float(cached["energy_mean"]) if cached.get("energy_mean") is not None else 0.5,
                        vocal_density=float(cached.get("vocal_density") or 0.0),
                        vocal_mean_pitch_hz=float(cached.get("vocal_mean_pitch_hz") or 0.0),
                        vocal_voiced_fraction=float(cached.get("vocal_voiced_fraction") or 0.0),
                        spectral_centroid_hz=float(cached.get("spectral_centroid_hz") or 0.0),
                    )
                    return meta, cached.get("genre")
                except Exception as exc:
                    _log.warning(f"compatibility: cached meta.json unreadable for '{name}': {exc}")

            # 2. No usable cache — analyze now (stem-aware fallback covers
            #    the post-prune case) and cache the result for next time.
            try:
                result = run_song_analysis(name)
                # run_song_analysis()'s return dict doesn't carry
                # energy_mean/vocal_density/spectral_centroid_hz (it writes
                # them straight to meta.json instead) — re-read the cache it
                # just wrote rather than duplicating that computation here.
                cached_extra: Dict[str, Any] = {}
                try:
                    import json as _json
                    cached_extra = _json.loads((d / "meta.json").read_text())
                except Exception:
                    pass
                meta = TrackMetadata(
                    title=name, artist=artist,
                    bpm=float(result.get("bpm") or 0.0),
                    key=result.get("key") or "",
                    mode=result.get("mode") or "",
                    camelot=result.get("camelot"),
                    genres=[result["genre"]] if result.get("genre") else [],
                    energy=float(cached_extra["energy_mean"]) if cached_extra.get("energy_mean") is not None else 0.5,
                    vocal_density=float(cached_extra.get("vocal_density") or 0.0),
                    vocal_mean_pitch_hz=float(cached_extra.get("vocal_mean_pitch_hz") or 0.0),
                    vocal_voiced_fraction=float(cached_extra.get("vocal_voiced_fraction") or 0.0),
                    spectral_centroid_hz=float(cached_extra.get("spectral_centroid_hz") or 0.0),
                )
                return meta, result.get("genre")
            except Exception as exc:
                _log.warning(f"compatibility: live analysis failed for '{name}' (non-critical): {exc}")

        # 3. Not in the library (or analysis failed) — external API.
        meta = client.lookup(name, artist=artist)
        return meta, (meta.genres[0] if meta.genres else None)

    meta_a, genre_a = _meta_for(req.song_a, req.artist_a)
    meta_b, genre_b = _meta_for(req.song_b, req.artist_b)

    # A song that resolves to nothing (no cached analysis, live analysis
    # failed or it isn't local, and the external API returned all-defaults)
    # yields bpm=0.0 / camelot=None. Scoring two of those produces a
    # confident-looking "compatible: true, energy_score 1.0" that is really a
    # comparison of two empty objects. Refuse rather than fabricate.
    for _field, _name, _meta in (
        ("song_a", req.song_a, meta_a),
        ("song_b", req.song_b, meta_b),
    ):
        if _meta.bpm == 0.0 and _meta.camelot is None:
            raise HTTPException(
                status_code=404,
                detail=f"No usable analysis or metadata for {_field}={_name!r}; "
                       "cannot compute a compatibility score.",
            )

    score = client.compatibility_score(meta_a, meta_b)

    return CompatibilityResult(
        song_a=req.song_a,
        song_b=req.song_b,
        compatible=score.get("compatible", False),
        overall=round(score.get("overall", 0.0), 3),
        bpm_score=round(score.get("bpm_score", 0.0), 3),
        key_score=round(score.get("key_score", 0.0), 3),
        energy_score=round(score.get("energy_score", 0.0), 3),
        genre_proximity=round(score.get("genre_proximity", 0.5), 3),
        timbral_similarity=round(score.get("timbral_similarity", 0.5), 3),
        vocal_clash_penalty=round(score.get("vocal_clash_penalty", 0.0), 3),
        bpm_a=round(meta_a.bpm, 1),
        bpm_b=round(meta_b.bpm, 1),
        camelot_a=meta_a.camelot,
        camelot_b=meta_b.camelot,
        genre_a=genre_a,
        genre_b=genre_b,
    )


@router.get("/compatibility/matches/{name}", tags=["analysis"])
def compatibility_matches(
    name: str,
    min_score: float = Query(85.0, ge=0.0, le=100.0,
                             description="Keep only matches at/above this score (0–100)"),
    limit: int = Query(50, ge=1, le=200),
):
    """Ranked list of library songs compatible with ``name``.

    Every analyzed song is scored with the full compatibility scorer (the
    same key/BPM/energy/genre/timbre/vocal model behind POST /compatibility),
    filtered to ``min_score`` and sorted best-first. Instant — cached
    analyses only; ``skipped_unanalyzed`` says how many songs weren't
    scored (run POST /library/analyze-missing to widen the pool).
    """
    from scripts.core.recommend import top_compatibility_matches

    src = _require_song(name)
    result = top_compatibility_matches(src, LIBRARY_DIR, min_score=min_score, limit=limit)
    if result.get("error"):
        raise HTTPException(status_code=409, detail=result["error"])
    return {"song": name, "min_score": min_score, **result}


# Structures already worked out, newest last. Analysing a whole song takes
# seconds, so one runs at a time and a repeated request costs nothing.
_STRUCTURES_KEPT = 16
_structures: "OrderedDict[tuple, Any]" = OrderedDict()
_structures_lock = threading.Lock()


def _song_structure(name: str, key_profile: str) -> Any:
    """SongStructure of the whole song, reused while its audio files are unchanged."""
    from scripts.core.audio_source import load_source_audio, resolve_source_file, stem_files
    from scripts.core.dj_analysis import analyze_structure
    from scripts.core.paths import song_dir

    source = resolve_source_file(name)
    files = ([source] if source else []) + stem_files(name)
    stamp = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)
    key = (name, key_profile, stamp)
    with _structures_lock:
        if key not in _structures:
            audio, sr = load_source_audio(name, sr=44100)
            _structures[key] = analyze_structure(
                audio, sr, key_profile=key_profile, stems_dir=song_dir(name))
            while len(_structures) > _STRUCTURES_KEPT:
                _structures.popitem(last=False)
        _structures.move_to_end(key)
        return _structures[key]


@router.get(
    "/analysis/v1/{name}/structure",
    response_model=StructureV1Response,
    tags=["analysis"],
)
def song_structure_v1(
    name: str,
    key_profile: KeyProfile = Query(
        "auto",
        description=(
            "Tonal profile for key detection: "
            "'ks' (Krumhansl-Schmuckler), 'edma' (EDM major), "
            "'edmm' (EDM major+minor), 'auto' (spectral-centroid-based selection)"
        ),
    ),
    include_beats: bool = Query(
        True,
        description=(
            "Include the full per-beat list (index/time/bar/beat_in_bar). "
            "Set false for a lighter payload on long tracks — bars/sections/"
            "key_segments are unaffected."
        ),
    ),
):
    """
    Versioned bars/beats/segments/per-phrase-key structure for a library
    track (DJ_ENGINE_IMPROVEMENT_PLAN.md §3.1).

    None of the other analysis routes expose this: POST /analyze's
    meta.json/analysis.json cache only carries the flat whole-track summary
    (bpm/key/camelot/phrase_boundaries) — no bars, no per-beat grid, no
    per-phrase key/confidence (added in §1.3). Those richer fields live only
    on the in-memory SongStructure dj_analysis.py computes, so this endpoint
    works it out from audio and keeps the last few results in memory.

    Unlike POST /analyze's internal 120 s analysis window (tuned for fast
    genre/BPM caching), this loads the FULL track — a structure endpoint
    that silently truncated to the first two minutes would miss the outro
    section and its key entirely, which is the whole point of exposing
    per-phrase key here. analyze_structure() runs ~2-5 s for a typical
    5-minute track, so this is still a synchronous GET, not a queued job.
    """
    _require_song(name)
    try:
        struct = _song_structure(name, key_profile)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return StructureV1Response(
        song=name,
        bpm=round(struct.bpm, 1),
        duration=round(struct.duration, 1),
        total_bars=struct.total_bars,
        key_name=struct.key_name,
        mode=struct.mode,
        camelot=struct.camelot,
        key_confidence=round(struct.key_confidence, 3),
        bars=[(round(float(s), 3), round(float(e), 3)) for s, e in struct.bars],
        beats=(
            [
                BeatInfo(index=b.index, time=round(b.time, 3), bar=b.bar, beat_in_bar=b.beat_in_bar)
                for b in struct.beats
            ]
            if include_beats
            else []
        ),
        sections=[
            SectionInfo(
                type=s.type,
                start_bar=s.start_bar,
                end_bar=s.end_bar,
                start_time=round(s.start_time, 2),
                end_time=round(s.end_time, 2),
                avg_energy=round(s.avg_energy, 3),
                avg_spectral=round(s.avg_spectral, 3),
                key_name=s.key_name,
                mode=s.mode,
                camelot=s.camelot,
                key_confidence=round(s.key_confidence, 3),
            )
            for s in struct.sections
        ],
        key_segments=[
            KeySegmentInfo(
                start_time=round(float(t), 2),
                key_name=kr.key_name,
                mode=kr.mode,
                camelot=kr.camelot,
                confidence=round(kr.confidence, 3),
            )
            for t, kr in struct.key_segments
        ],
        downbeat_times=[round(float(t), 3) for t in struct.downbeat_times],
    )


@router.post("/analyze", response_model=JobResponse, status_code=202, tags=["analysis"])
def analyze_song(
    req: AnalyzeRequest,
    background_tasks: BackgroundTasks = None,
    key_profile: KeyProfile = Query(
        "auto",
        description=(
            "Tonal profile for key detection: "
            "'ks' (Krumhansl-Schmuckler), "
            "'edma' (EDM major), "
            "'edmm' (EDM major+minor), "
            "'auto' (spectral-centroid-based selection)"
        ),
    ),
):
    _check_job_cap()
    _require_song(req.song)
    job_id = job_store.create_job(JobType.ANALYZE, {"song": req.song, "key_profile": key_profile})
    job_store.submit_job(job_id, task_analyze, song=req.song, key_profile=key_profile)
    return job_store.job_to_response(job_store.get_job(job_id))


@router.get("/recommend/{name}", tags=["analysis"])
def recommend_songs(
    name: str,
    limit: int = Query(5, ge=1, le=20),
):
    """
    Return the top compatible songs for a given library track.

    Analysed songs come from their ``meta.json``. The first call after a start
    also estimates the tempo of up to 120 unanalysed songs, which may take
    20–30 s; later calls are typically < 1 s. Nothing is written.
    """
    from scripts.core.recommend import get_recommendations

    src = _require_song(name)
    recommendations = get_recommendations(src, LIBRARY_DIR, limit=limit)
    return {"song": name, "recommendations": recommendations}


@router.get("/library/similar/{name}", tags=["index"])
def similar_songs(
    name: str,
    k: int = Query(5, ge=1, le=20, description="Number of results"),
):
    """
    Return the top-k most similar songs using the RAG vector index.

    Similarity is weighted cosine distance over a 35-dim feature vector:
    BPM (40%), key/mode (35%), energy (10%), rhythm (8%), vocal/timbre (7%).

    Much richer than pure BPM matching — takes key, energy, groove, and
    vocal density into account simultaneously.
    """
    _require_song(name)
    try:
        from scripts.core.music_index import get_index
        idx = get_index()
        # An unindexed song is added in memory only: a GET must not write to
        # the shared library or the index file
        if name not in idx._songs:
            idx.upsert_song(name, persist=False)
        results = idx.search(name, k=k)
        return {"source": name, "similar": results, "engine": "rag_vector"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/index/stats", tags=["index"])
def index_stats():
    """Return statistics about the RAG music index."""
    try:
        from scripts.core.music_index import get_index
        return get_index().get_stats()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post(
    "/index/rebuild",
    response_model=JobResponse,
    status_code=202,
    tags=["index"],
    dependencies=[Depends(require_operator)],
)
def rebuild_index(background_tasks: BackgroundTasks = None):
    """
    Rebuild the RAG vector index for all library songs.
    Runs as an async job — poll /jobs/{job_id} for progress.
    """
    _check_job_cap()
    job_id = job_store.create_job(JobType.ANALYZE, {"type": "index_rebuild"})
    job_store.submit_job(job_id, task_rebuild_index)
    return job_store.job_to_response(job_store.get_job(job_id))


# ---------------------------------------------------------------------------
# Stage 3A — CLAP Crate Digger (semantic similarity search)
# ---------------------------------------------------------------------------

@router.get("/library/crate-search", tags=["analysis"])
def crate_search(
    q: Optional[str] = Query(None, description="Text query ('dark minimal techno')"),
    name: Optional[str] = Query(None, description="Library song name to use as audio query"),
    k: int = Query(10, ge=1, le=50, description="Number of results"),
    camelot: Optional[str] = Query(None, description="Camelot key filter, e.g. '10A'"),
    bpm_min: Optional[float] = Query(None, description="Minimum BPM filter"),
    bpm_max: Optional[float] = Query(None, description="Maximum BPM filter"),
):
    """
    Semantic similarity search using CLAP 512-D embeddings.

    At least one of ``q`` (text) or ``name`` (song) must be provided.
    When both are supplied, their embeddings are averaged before search.

    Requires ``laion_clap`` (``pip install laion_clap``).  Falls back to the
    35-D music_index.py search when CLAP is not installed; text queries are
    degraded to a name-substring keyword match in that case.

    Returns the top-k results sorted by similarity descending.
    """
    if not q and not name:
        raise HTTPException(status_code=400, detail="Provide at least one of: q (text) or name (song)")

    bpm_range = None
    if bpm_min is not None or bpm_max is not None:
        bpm_range = (float(bpm_min or 0.0), float(bpm_max or 9999.0))

    try:
        from scripts.core.crate_digger import get_digger
        digger = get_digger()
        if digger.is_empty():
            raise HTTPException(
                status_code=404,
                detail="CLAP index is empty — run POST /library/build-clap-index first",
            )
        results = digger.find_similar(
            query_name=name,
            query_text=q,
            k=k,
            camelot_filter=camelot,
            bpm_range=bpm_range,
        )
        return {
            "query_text": q,
            "query_name": name,
            "results": [
                {
                    "name": r.name,
                    "score": round(r.score, 4),
                    "bpm": r.bpm,
                    "key": r.key,
                    "camelot": r.camelot,
                    "energy": r.energy,
                    "backend": r.backend,
                }
                for r in results
            ],
            "backend": results[0].backend if results else "none",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post(
    "/library/build-clap-index",
    response_model=JobResponse,
    status_code=202,
    tags=["analysis"],
    dependencies=[Depends(require_operator)],
)
def build_clap_index(
    force: bool = Query(False, description="Re-embed all songs even if already indexed"),
):
    """
    Build (or update) the CLAP 512-D embedding index for the whole library.

    Uses LAION-CLAP (``pip install laion_clap``) when available; falls back
    to the 35-D music_index.py embeddings.

    Already-indexed songs are skipped unless ``force=True``.

    Returns a job_id for SSE tracking.
    """
    _check_job_cap()

    def _task_build_clap(job_id: str) -> None:
        try:
            from scripts.core.crate_digger import get_digger
            job_store.update_job(job_id, status="running", progress=0.05,
                                 message="Initialising CLAP index…")

            def _progress(frac: float):
                job_store.update_job(
                    job_id, progress=max(0.05, min(0.95, frac)),
                    message=f"Embedding songs… {int(frac * 100)}%",
                )

            digger = get_digger()
            digger.index_library(progress_cb=_progress, force=force)
            stats = digger.get_stats()
            job_store.update_job(
                job_id, status="done", progress=1.0,
                message=f"CLAP index built: {stats['n_songs']} songs",
                result=stats,
            )
        except Exception as exc:
            # Propagate so the job wrapper marks the job FAILED instead of DONE
            raise RuntimeError(f"CLAP index build failed: {exc}") from exc

    job_id = job_store.create_job(JobType.ANALYZE, {"type": "build_clap_index", "force": force})
    job_store.submit_job(job_id, _task_build_clap)
    return job_store.job_to_response(job_store.get_job(job_id))
