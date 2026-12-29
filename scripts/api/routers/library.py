"""
scripts/api/routers/library.py — Song library management endpoints.

GET  /library                              — list all songs + stats
GET  /library/names                        — lightweight song name list
GET  /library/{name}                       — single song detail
DELETE /library/{name}                     — remove song from library
GET  /library/{name}/audio                 — stream the full.wav
GET  /library/{name}/stems/{stem}          — stream a specific stem
GET  /library/{name}/export-cues           — export cue points (rekordbox|serato)
GET  /outputs/{session_id}/{filename}      — stream a rendered mix
POST /library/calibrate-lufs               — compute per-stem LUFS targets
POST /library/initialize                   — one-shot pipeline
"""

from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response

from scripts.api import jobs as job_store
from scripts.api.auth import require_operator
from scripts.api.routers._helpers import _check_job_cap, _require_song, _song_info, _stem_file
from scripts.api.routers.events import emit_library_changed
from scripts.api.routers.stems import _stem_split_enabled
from scripts.api.schemas import (
    DeleteBatchRequest,
    InitializeLibraryRequest,
    JobResponse,
    JobType,
    KeyProfile,
    LibraryListResponse,
    LibraryStats,
    MixStorageResponse,
    MixSweepResponse,
    ProcessingStatusResponse,
    SongInfo,
    StorageEvictResponse,
    StoragePruneResponse,
    StorageStatusResponse,
)
from scripts.api.tasks import task_analyze_missing, task_initialize_library, task_scan_broken
from scripts.core.logging_utils import get_logger
from scripts.core.paths import LIBRARY_DIR, OUTPUTS_DIR, user_outputs_dir

_log = get_logger(__name__)

router = APIRouter()


@router.get("/library", response_model=LibraryListResponse, tags=["library"])
def list_library(
    page: int = Query(1, ge=1),
    per_page: int = Query(50, ge=1, le=5000),
    search: Optional[str] = Query(None, description="Filter by name (case-insensitive substring)"),
    sizes: bool = Query(True, description="False skips the walk over every file; the sizes come back null"),
):
    all_dirs = sorted(
        (d for d in LIBRARY_DIR.iterdir() if d.is_dir()),
        key=lambda d: d.name.lower(),
    )
    if search:
        pat = search.lower()
        all_dirs = [d for d in all_dirs if pat in d.name.lower()]

    total = len(all_dirs)
    page_dirs = all_dirs[(page - 1) * per_page : page * per_page]
    songs = [_song_info(d) for d in page_dirs]

    total_gb: Optional[float] = None
    if sizes:
        total_gb = sum(
            f.stat().st_size
            for d in LIBRARY_DIR.iterdir() if d.is_dir()
            for f in d.rglob("*") if f.is_file()
        ) / 1_073_741_824

    try:
        from scripts.core.config import cfg
        cap_gb = cfg.library.max_size_gb
    except Exception:
        cap_gb = 50.0

    songs_with_stems = sum(
        1 for d in LIBRARY_DIR.iterdir()
        if d.is_dir() and _stem_file(d, "vocals") is not None
    )

    stats = LibraryStats(
        total_songs=total,
        total_size_gb=round(total_gb, 2) if total_gb is not None else None,
        cap_gb=cap_gb,
        within_cap=total_gb <= cap_gb if total_gb is not None else None,
        songs_with_stems=songs_with_stems,
    )
    return LibraryListResponse(stats=stats, songs=songs)


@router.get("/library/names", tags=["library"])
def list_library_names(
    with_wav: bool = Query(False, description="Only songs that have full.wav"),
    with_stems: bool = Query(False, description="Only songs that have Demucs stems"),
):
    """
    Return ALL song names in the library — lightweight, no pagination.
    Use this instead of /library?per_page=... when you only need the names.
    """
    all_dirs = sorted(
        (d for d in LIBRARY_DIR.iterdir() if d.is_dir()),
        key=lambda d: d.name.lower(),
    )
    names = []
    for d in all_dirs:
        if with_wav and not (d / "full.wav").exists():
            continue
        if with_stems and not any(
            (d / f"{s}.wav").exists() or (d / f"{s}.flac").exists()
            for s in ("vocals", "drums", "bass", "other")
        ):
            continue
        names.append(d.name)
    return {"names": names, "count": len(names)}


@router.get("/library/processing-status", response_model=ProcessingStatusResponse, tags=["library"])
def processing_status():
    """
    Segregates every song in the library into one of four processing buckets,
    for the live "Processing Queue" panel on the Operations page (polled
    every ~1s). Cheap — just file-existence checks, no audio decoding.
    """
    import time

    from scripts.api.routers._helpers import _stem_file
    from scripts.core.analysis_pipeline import has_analysis as _has_analysis

    fully_processed: List[str] = []
    stems_only: List[str] = []
    analysis_only: List[str] = []
    unprocessed: List[str] = []

    for d in sorted(LIBRARY_DIR.iterdir(), key=lambda p: p.name.lower()):
        if not d.is_dir():
            continue
        has_stems = any(_stem_file(d, s) is not None for s in ("vocals", "drums", "bass", "other"))
        analyzed = _has_analysis(d)
        if has_stems and analyzed:
            fully_processed.append(d.name)
        elif has_stems:
            stems_only.append(d.name)
        elif analyzed:
            analysis_only.append(d.name)
        else:
            unprocessed.append(d.name)

    total = len(fully_processed) + len(stems_only) + len(analysis_only) + len(unprocessed)
    return ProcessingStatusResponse(
        fully_processed=fully_processed,
        stems_only=stems_only,
        analysis_only=analysis_only,
        unprocessed=unprocessed,
        total=total,
        generated_at=time.time(),
    )


@router.post(
    "/library/analyze-missing",
    response_model=JobResponse,
    status_code=202,
    tags=["library", "analysis"],
    dependencies=[Depends(require_operator)],
)
def analyze_missing(
    key_profile: KeyProfile = Query(
        "auto",
        description="Tonal profile for key detection: 'ks', 'edma', 'edmm', or 'auto'",
    ),
    force: bool = Query(
        False,
        description="Re-analyze every song, including ones that already have "
        "analysis data. Use after analysis-algorithm fixes (e.g. the BPM "
        "octave-error fix) to refresh stale cached values.",
    ),
):
    """
    Batch-analyze every library song currently missing BPM/key/energy data.

    Scans the library for songs where `has_analysis()` is False, then runs
    `run_song_analysis()` on each as a single background job (poll /jobs/{id}
    or subscribe to SSE for live per-song progress). Best-effort — one
    song's failure doesn't stop the rest. With `force=true`, re-analyzes
    the entire library instead (refreshes stale cached BPM/key values).
    """
    _check_job_cap()
    job_id = job_store.create_job(
        JobType.ANALYZE,
        {"type": "analyze_missing", "key_profile": key_profile, "force": force},
    )
    job_store.submit_job(job_id, task_analyze_missing, key_profile=key_profile, force=force)
    return job_store.job_to_response(job_store.get_job(job_id))


@router.get("/library/storage", response_model=StorageStatusResponse, tags=["library", "storage"])
def storage_status():
    """
    Storage overview backed by scripts/core/library.py:LibraryManager — pruning
    and LRU eviction logic that already existed but was never exposed via the API.
    """
    from scripts.core.config import cfg
    from scripts.core.library import get_library_manager

    mgr = get_library_manager()
    songs = mgr.list_songs()
    with_raw = sum(1 for s in songs if s.has_full_wav)

    return StorageStatusResponse(
        library_dir=LIBRARY_DIR.name,
        outputs_dir=OUTPUTS_DIR.name,
        total_songs=len(songs),
        total_size_gb=round(mgr.get_size_gb(), 2),
        cap_gb=mgr.max_size_gb,
        within_cap=mgr.get_size_gb() <= mgr.max_size_gb,
        songs_with_full_wav=with_raw,
        songs_stems_only=len(songs) - with_raw,
        prune_on_download=cfg.library.prune_on_download,
        keep_raw_after_separation=cfg.library.keep_raw_after_separation,
    )


@router.post(
    "/library/storage/prune",
    response_model=StoragePruneResponse,
    tags=["library", "storage"],
    dependencies=[Depends(require_operator)],
)
def storage_prune(
    dry_run: bool = Query(True, description="Preview without deleting — defaults True for safety"),
):
    """
    Preview, or with ``dry_run=false`` do, the following: delete full.wav AND full_enhanced.wav for every song that already has
    all 4 stems — both are redundant once stems exist. Synchronous: it's
    just file deletes, fast even across a large library.

    Both branches use force=False deliberately. force=True bypasses the
    all-4-stems check entirely (see prune_raw()/prune_enhanced()'s
    docstrings) — a prior version of this endpoint used force=True on the
    full.wav branch, which meant calling this on a freshly-downloaded,
    never-split song (full.wav only, no stems, no full_enhanced.wav) deleted
    its only audio outright, contradicting this endpoint's own docstring
    ("for every song that already has all 4 stems") and confirmed by direct
    reproduction. Neither branch should ever delete a song's last remaining
    source audio, full stop — that's the actual invariant this endpoint
    exists to respect, not just a property of the full_enhanced.wav branch.

    full_enhanced.wav is checked independently of full.wav (not only as a
    fallback) because a song can have full_enhanced.wav as its only
    remaining full-length audio — e.g. full.wav was already pruned/evicted
    before stems finished — and that file was never swept by anything until
    prune_enhanced() existed.
    """
    from scripts.core.library import get_library_manager

    mgr = get_library_manager()
    pruned: List[str] = []
    freed_bytes = 0
    for entry in mgr.list_songs():
        song_dir_path = Path(entry.path)

        if entry.has_full_wav:
            full_wav = song_dir_path / "full.wav"
            size = full_wav.stat().st_size if full_wav.exists() else 0
            if mgr.prune_raw(entry.name, force=False, dry_run=dry_run):
                pruned.append(entry.name)
                freed_bytes += size

        enhanced_wav = song_dir_path / "full_enhanced.wav"
        if enhanced_wav.exists():
            size = enhanced_wav.stat().st_size
            if mgr.prune_enhanced(entry.name, force=False, dry_run=dry_run):
                if entry.name not in pruned:
                    pruned.append(entry.name)
                freed_bytes += size

    return StoragePruneResponse(
        pruned=pruned, freed_mb=round(freed_bytes / 1_048_576, 1), dry_run=dry_run,
    )


@router.post(
    "/library/storage/evict",
    response_model=StorageEvictResponse,
    tags=["library", "storage"],
    dependencies=[Depends(require_operator)],
)
def storage_evict(
    target_gb: Optional[float] = Query(None, description="Evict until under this size (default: configured cap)"),
    dry_run: bool = Query(True, description="Preview without deleting — defaults True for safety"),
):
    """
    Manually trigger LRU eviction (oldest-accessed songs lose full.wav first,
    then whole song directories if still over budget). Defaults to a dry run
    so you can see what would be deleted before committing to it.
    """
    from scripts.core.library import get_library_manager

    mgr = get_library_manager()
    size_before = mgr.get_size_gb()
    evicted = mgr.evict_lru(target_gb=target_gb, dry_run=dry_run)
    size_after = mgr.get_size_gb() if not dry_run else size_before
    return StorageEvictResponse(
        evicted=evicted, dry_run=dry_run,
        size_before_gb=round(size_before, 2), size_after_gb=round(size_after, 2),
    )


# ---------------------------------------------------------------------------
# Per-user rendered-mix retention (outputs/<uid>/) — distinct from the library
# storage endpoints above, which manage the shared source catalog.
# ---------------------------------------------------------------------------

@router.get("/library/mixes/storage", response_model=MixStorageResponse, tags=["library", "storage"])
def mix_storage_status():
    """The acting user's rendered-mix footprint and how it sits against the
    retention limits. Reports on ``outputs/<uid>/`` only."""
    import time

    from scripts.core.config import cfg
    from scripts.core.mix_retention import _dir_mtime, _dir_size

    rc = cfg.retention
    root = user_outputs_dir()
    now = time.time()

    mixes = [p for p in root.iterdir() if p.is_dir()] if root.is_dir() else []
    total_bytes = sum(_dir_size(p) for p in mixes)
    ages = sorted((now - _dir_mtime(p)) / 86_400 for p in mixes)

    return MixStorageResponse(
        outputs_dir=f"{OUTPUTS_DIR.name}/{root.name}",
        mix_count=len(mixes),
        total_size_mb=round(total_bytes / 1_048_576, 1),
        oldest_mix_age_days=round(ages[-1], 2) if ages else None,
        newest_mix_age_days=round(ages[0], 2) if ages else None,
        max_age_days=rc.mix_max_age_days,
        max_count=rc.mix_max_count,
        within_cap=len(mixes) <= rc.mix_max_count,
    )


@router.post("/library/mixes/sweep", response_model=MixSweepResponse, tags=["library", "storage"])
def mix_storage_sweep(
    dry_run: bool = Query(True, description="Preview without deleting — defaults True for safety"),
):
    """Apply the TTL + count cap to the acting user's ``outputs/<uid>/``.
    Runs automatically after each render when ``retention.sweep_after_render``
    is set; this is the manual trigger."""
    from scripts.core.mix_retention import sweep_current_user

    result = sweep_current_user(dry_run=dry_run)
    return MixSweepResponse(**{k: v for k, v in result.as_dict().items() if k != "freed_bytes"})


@router.get("/library/{name}", response_model=SongInfo, tags=["library"])
def get_song(name: str):
    return _song_info(_require_song(name))


@router.delete("/library/{name}", tags=["library"], dependencies=[Depends(require_operator)])
def delete_song(name: str, background: BackgroundTasks = None):
    import shutil

    from scripts.core.library import get_library_manager

    d = _require_song(name)
    shutil.rmtree(d)
    # Without this, LibraryManager's separate .index.json keeps a phantom
    # entry for the deleted song forever — inflating /library/storage's
    # total_songs count and corrupting evict_lru()'s LRU ordering, since
    # both read from this same index rather than scanning LIBRARY_DIR live.
    get_library_manager().unregister(name)
    if background is not None:   # None when called outside a request
        background.add_task(emit_library_changed)
    return {"deleted": name}


@router.post("/library/delete-batch", tags=["library"], dependencies=[Depends(require_operator)])
def delete_songs_batch(req: DeleteBatchRequest, background: BackgroundTasks = None):
    """
    Delete multiple songs in one call — the bulk-delete counterpart to
    DELETE /library/{name}. Backs the "Scan for broken songs" results panel
    so confirming N deletions doesn't mean N sequential requests from the
    frontend. Best-effort: one song failing to delete doesn't abort the rest.
    """
    import shutil

    from scripts.core.library import get_library_manager

    mgr = get_library_manager()
    deleted: List[str] = []
    failed: List[dict] = []
    for name in req.names:
        try:
            d = _require_song(name)
            shutil.rmtree(d)
            # Same phantom-index-entry fix as DELETE /library/{name} — see its comment.
            mgr.unregister(name)
            deleted.append(name)
        except HTTPException as e:
            failed.append({"name": name, "error": str(e.detail)})
        except Exception as e:
            # Log the detail, return a generic message: str(e) on an arbitrary
            # exception leaks filesystem paths and internals to the client.
            _log.warning(f"bulk delete failed for '{name}': {e}")
            failed.append({"name": name, "error": "deletion failed"})
    if deleted and background is not None:
        background.add_task(emit_library_changed)
    return {"deleted": deleted, "failed": failed}


@router.post(
    "/library/scan-broken",
    response_model=JobResponse,
    status_code=202,
    tags=["library"],
    dependencies=[Depends(require_operator)],
)
def scan_broken():
    """
    Health-scan every song in the library for structural damage — no
    playable audio source, an audio file that fails to decode, or a corrupt
    meta.json/analysis.json — without deleting anything.

    Returns a job_id; poll it (or subscribe via SSE) and read
    `result.broken` (a list of `{name, reasons}`) once status is COMPLETED.
    Pair with POST /library/delete-batch to remove confirmed-broken songs
    once the user has reviewed the results — this endpoint never deletes.

    Deliberately does NOT flag songs that simply haven't been analyzed yet
    (no meta.json/analysis.json at all) — that's the normal pending state
    already covered by "Analyze missing", not damage.
    """
    _check_job_cap()
    job_id = job_store.create_job(JobType.ANALYZE, {"type": "scan_broken"})
    job_store.submit_job(job_id, task_scan_broken)
    return job_store.job_to_response(job_store.get_job(job_id))


@router.get("/library/{name}/audio", tags=["library"])
def stream_audio(name: str):
    _require_song(name)
    from scripts.core.audio_source import load_source_audio, resolve_source_file

    # Prefer streaming an existing file (full.wav → full_enhanced.wav) directly.
    src = resolve_source_file(name)
    if src is not None:
        return FileResponse(str(src), media_type="audio/wav", filename=f"{name}.wav")

    # No single-file source — reconstruct from Demucs stems on the fly and
    # stream the summed mix from memory (no library mutation).
    try:
        import io

        import soundfile as sf
        audio, sr = load_source_audio(name, sr=44100, mono=True)
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV")
        return Response(
            content=buf.getvalue(),
            media_type="audio/wav",
            headers={"Content-Disposition": f'inline; filename="{name}.wav"'},
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"No source audio for {name!r}")


@router.get("/library/{name}/stems/{stem}", tags=["library"])
def stream_stem(name: str, stem: str):
    if stem not in ("vocals", "drums", "bass", "other"):
        raise HTTPException(status_code=400, detail="stem must be one of: vocals drums bass other")
    d = _require_song(name)
    f = _stem_file(d, stem)
    if f is None:
        raise HTTPException(status_code=404, detail=f"{stem} stem not found for {name!r}")
    media_type = "audio/flac" if f.suffix == ".flac" else "audio/wav"
    return FileResponse(str(f), media_type=media_type, filename=f"{name}_{stem}{f.suffix}")


# ---------------------------------------------------------------------------
# Outputs (rendered mixes)
# ---------------------------------------------------------------------------

@router.get("/outputs/{session_id}/{filename}", tags=["outputs"])
def stream_output(session_id: str, filename: str):
    # Strip to final path component — rejects ../, absolute paths, and
    # embedded separators. CodeQL recognizes Path().name as a sanitizer.
    safe_session  = Path(session_id).name
    safe_filename = Path(filename).name
    if not safe_session or not safe_filename or safe_session != session_id or safe_filename != filename:
        raise HTTPException(status_code=400, detail="Invalid path component.")
    # Anchor on the caller's own output root, not the shared OUTPUTS_DIR — a
    # traversal that cleared the .name guard must still not reach another user.
    root = user_outputs_dir()
    path = (root / safe_session / safe_filename).resolve()
    if not str(path).startswith(str(root.resolve())):
        raise HTTPException(status_code=400, detail="Invalid path component.")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Output not found")
    # Mixes are .wav; CREDITS.txt and manifest.json sit beside them and take
    # their own type from the suffix.
    media_type = "audio/wav" if path.suffix.lower() == ".wav" else None
    return FileResponse(str(path), media_type=media_type, filename=safe_filename)


# ---------------------------------------------------------------------------
# Full library initialisation (stem split → compress → index, one job)
# ---------------------------------------------------------------------------

@router.post(
    "/library/calibrate-lufs",
    response_model=JobResponse,
    status_code=202,
    tags=["library"],
    dependencies=[Depends(require_operator)],
)
def calibrate_stem_lufs():
    """
    Compute per-stem-type LUFS corpus targets across the whole library.

    Iterates every song that has Demucs stems, measures integrated LUFS for
    each stem type (drums / bass / vocals / other), and writes the per-type
    means to ``data/stem_lufs_targets.json``.  Subsequent remix calls will use
    these corpus-derived targets instead of the fixed per stem fallbacks.

    Run this once after initial library setup, or after adding many new tracks.
    Returns a job_id for SSE tracking.
    """
    _check_job_cap()

    def _task_calibrate_lufs(job_id: str) -> None:
        try:
            from scripts.core.mastering import analyze_library_stem_targets, save_stem_targets
            from scripts.core.paths import DATA_DIR

            job_store.update_job(job_id, status="running", progress=0.1,
                                 message="Scanning library stems…")
            targets = analyze_library_stem_targets()
            job_store.update_job(job_id, progress=0.9, message="Saving targets…")
            save_stem_targets(targets, cache_path=DATA_DIR / "stem_lufs_targets.json")
            job_store.update_job(job_id, status="done", progress=1.0,
                                 message="Stem LUFS calibration complete",
                                 result=targets)
        except Exception as exc:
            # Propagate so the job wrapper marks the job FAILED instead of DONE
            raise RuntimeError(f"Calibration failed: {exc}") from exc

    job_id = job_store.create_job(JobType.ANALYZE, {"type": "calibrate_lufs"})
    job_store.submit_job(job_id, _task_calibrate_lufs)
    return job_store.job_to_response(job_store.get_job(job_id))


@router.get("/library/{name}/export-cues", tags=["library"])
def export_cues(
    name: str,
    fmt: str = Query("rekordbox", description="Export format: 'rekordbox' or 'serato'"),
):
    """
    Export RemixMate cue points and phrase boundaries for a song to DJ software format.

    Reads the song's analysis file (``analysis.json``) for phrase boundaries and BPM.
    Returns the exported file as a download (``Content-Disposition: attachment``).

    Formats
    -------
    rekordbox
        Standard rekordbox 6+ XML collection file with HOT CUE and MEMORY CUE markers.
        Compatible with rekordbox 6+, DJay Pro (via XML import), and VirtualDJ.
        Returns ``application/xml``.

    serato
        Serato Markers2 GEOB ID3 tags written into the song's .mp3 file and returned
        as ``audio/mpeg``.  Requires mutagen (``pip install mutagen``).
        Only works when the song was downloaded as an .mp3 (not WAV).

    The first phrase boundary is used as Cue 1, each subsequent boundary as further cues.
    If no analysis exists, only Cue 1 at 0.0 s is exported and BPM is 0.
    """
    import json
    import tempfile

    from fastapi.responses import FileResponse as _FileResponse

    song_dir = _require_song(name)
    fmt = fmt.lower().strip()

    if fmt not in ("rekordbox", "serato"):
        raise HTTPException(status_code=400, detail=f"Unknown format {fmt!r}. Use 'rekordbox' or 'serato'.")

    # ── Load analysis if present ──────────────────────────────────────────────
    analysis_path = song_dir / "analysis.json"
    bpm: float = 0.0
    phrase_boundaries: list[float] = []
    artist: str = ""
    duration: float = 0.0

    if analysis_path.exists():
        try:
            data = json.loads(analysis_path.read_text())
            bpm = float(data.get("bpm", 0.0))
            phrase_boundaries = [float(t) for t in data.get("phrase_boundaries", [])]
            artist = str(data.get("artist", ""))
            duration = float(data.get("duration", 0.0))
        except Exception:
            pass  # fall through to defaults

    # Every boundary goes out as a memory cue. A deck has 8 hot cues, so those
    # are spread over the whole song instead of filling up in the first minutes.
    cue_points = phrase_boundaries or [0.0]
    if len(cue_points) > 8:
        cue_points = [cue_points[round(i * (len(cue_points) - 1) / 7)] for i in range(8)]

    try:
        from scripts.core.cue_export import export_cues as _export_cues
    except ImportError as e:
        raise HTTPException(status_code=500, detail=f"cue_export module unavailable: {e}")

    if fmt == "rekordbox":
        # Write to a temp file, stream it, then clean up
        with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as f:
            tmp_path = Path(f.name)
        try:
            _export_cues(
                song_name=name,
                cue_points=cue_points,
                phrase_boundaries=phrase_boundaries,
                bpm=bpm,
                fmt="rekordbox",
                output_path=tmp_path,
                # library relative: the XML is downloaded, so a server path would leak and never resolve
                audio_path=Path("library", name, "full.wav") if (song_dir / "full.wav").exists() else None,
                artist=artist,
                total_time_s=duration,
            )
            # FileResponse streams the file; FastAPI deletes it after sending via background task
            return _FileResponse(
                str(tmp_path),
                media_type="application/xml",
                filename=f"{name}_rekordbox.xml",
                background=_delete_tmp(tmp_path),
            )
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=str(exc))

    # serato — need an mp3 source file
    mp3_candidates = list(song_dir.glob("*.mp3"))
    if not mp3_candidates:
        raise HTTPException(
            status_code=422,
            detail=(
                "Serato export requires an .mp3 source file. "
                f"No .mp3 found in library/{name}/. "
                "Download the track as MP3 first."
            ),
        )
    src_mp3 = mp3_candidates[0]
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tmp_path = Path(f.name)
    try:
        # Source and destination must differ: the exporter copies audio_path to
        # output_path, and copying a file onto itself raises SameFileError.
        _export_cues(
            song_name=name,
            cue_points=cue_points,
            phrase_boundaries=phrase_boundaries,
            bpm=bpm,
            fmt="serato",
            output_path=tmp_path,
            audio_path=src_mp3,
        )
        return _FileResponse(
            str(tmp_path),
            media_type="audio/mpeg",
            filename=f"{name}_serato.mp3",
            background=_delete_tmp(tmp_path),
        )
    except ImportError as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=501,
            detail=f"mutagen not installed — cannot write Serato tags. Install with: pip install mutagen. ({exc})",
        )
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(exc))


def _delete_tmp(path: Path):
    """Background task that removes a temp file after the response is sent."""
    from starlette.background import BackgroundTask
    return BackgroundTask(lambda: path.unlink(missing_ok=True))


@router.post(
    "/library/initialize",
    response_model=JobResponse,
    status_code=202,
    tags=["library"],
    dependencies=[Depends(require_operator), Depends(_stem_split_enabled)],
)
def initialize_library(req: InitializeLibraryRequest, background_tasks=None):
    """
    One-shot pipeline: stem-split all unsplit songs → FLAC compress → rebuild RAG index.
    Returns a single job_id so the frontend can track all three phases from one progress bar.
    """
    _check_job_cap()
    job_id = job_store.create_job(
        JobType.ANALYZE, {"type": "initialize_library"}
    )
    job_store.submit_job(
        job_id, task_initialize_library,
        enhance=req.enhance,
        model=req.model,
        delete_wav=req.delete_wav,
        run_compress=req.run_compress,
        run_index=req.run_index,
    )
    return job_store.job_to_response(job_store.get_job(job_id))
