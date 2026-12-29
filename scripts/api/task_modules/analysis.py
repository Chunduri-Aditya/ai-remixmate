"""
scripts/api/task_modules/analysis.py — Music analysis and indexing task functions.

task_analyze         — genre + structure analysis
task_rebuild_index   — rebuild RAG music index
task_initialize_library — one-shot pipeline (stem split → compress → index)
"""

from typing import Any, Dict, List, Optional

from scripts.api.jobs import update_job
from scripts.core.audit import log_audit
from scripts.core.logging_utils import get_logger
from scripts.core.paths import LIBRARY_DIR, song_dir

_log = get_logger(__name__)


def _index_upsert(song_name: str) -> None:
    """Non-blocking helper: upsert a song into the RAG music index."""
    try:
        from scripts.core.music_index import get_index
        get_index().upsert_song(song_name)
    except Exception as exc:
        _log.warning(f"music_index.upsert_song('{song_name}') failed (non-critical): {exc}")


def task_analyze(
    job_id: str,
    song: str,
    key_profile: str = "auto",
) -> Dict[str, Any]:
    from scripts.core.analysis_pipeline import run_song_analysis

    log_audit("analyze_start", resource=song, job_id=job_id)

    def _cb(frac: float, msg: str) -> None:
        update_job(job_id, progress=frac, message=msg)

    try:
        result = run_song_analysis(song, key_profile=key_profile, progress_cb=_cb)
    except ValueError as exc:
        # Structure analysis needs at least one bar (4 beats); with fewer it
        # fails deep inside with an opaque error. Confirm beatlessness on the
        # failure path only, so a successful analysis never pays for it.
        from scripts.core.audio_source import load_source_audio
        from scripts.core.beat_tracker import get_configured_tracker

        audio, sr = load_source_audio(song, sr=44100, duration=120.0)
        if len(get_configured_tracker().track(audio, sr).beat_times) < 4:
            raise ValueError(f"no beats detected in {song!r}") from exc
        raise
    if result.get("save_error"):
        raise RuntimeError(f"analysis of {song!r} was not saved: {result['save_error']}")

    log_audit("analyze_complete", resource=song, job_id=job_id,
              metadata={"genre": result.get("genre"), "bpm": result.get("bpm"),
                        "key": result.get("key"), "camelot": result.get("camelot")})
    return result


def task_analyze_missing(job_id: str, key_profile: str = "auto", force: bool = False) -> Dict[str, Any]:
    """
    Batch-analyze every library song that's missing BPM/key/energy data
    (i.e. ``has_analysis(song_dir)`` is False — no usable ``meta.json`` yet).
    With ``force=True``, re-analyzes every song regardless — the escape
    hatch for refreshing values cached before an analysis-algorithm fix
    (e.g. the BPM octave-error fix in beat_tracker.resolve_bpm_octave).

    Best-effort: one song failing doesn't abort the batch. This is the
    backend for the "Analyze all missing" button on Library Atlas — before
    this, filling gaps meant clicking Analyze per-row, one song at a time.
    """
    from scripts.core.analysis_pipeline import has_analysis, run_song_analysis
    from scripts.core.audio_source import has_source_audio
    from scripts.core.library import is_playlist_artifact

    # Playlist artifacts and folders with no audio are not songs: skip them
    # rather than analysing them or reporting them as failures.
    targets = [
        d.name for d in sorted(LIBRARY_DIR.iterdir())
        if d.is_dir() and (force or not has_analysis(d))
        and not is_playlist_artifact(d) and has_source_audio(d.name)
    ]
    total = len(targets)
    done = 0
    failed: List[Dict[str, str]] = []

    log_audit("analyze_missing_start", resource=f"{total} songs", job_id=job_id)
    update_job(job_id, progress=0.01, message=f"Analyzing {total} song(s) missing data…")

    for i, name in enumerate(targets):
        base = i / max(total, 1)
        step = 1.0 / max(total, 1)

        def _cb(frac: float, msg: str, _base=base, _step=step, _i=i, _name=name) -> None:
            prog = _base + _step * frac
            update_job(job_id, progress=round(min(prog, 0.99), 3),
                       message=f"[{_i + 1}/{total}] {_name[:40]} — {msg}")

        try:
            result = run_song_analysis(name, key_profile=key_profile, progress_cb=_cb)
            if result.get("save_error"):
                raise RuntimeError(f"not saved: {result['save_error']}")
            done += 1
        except Exception as exc:
            failed.append({"song": name, "error": str(exc)})
            _log.warning(f"analyze_missing: '{name}' failed (non-critical): {exc}")

    summary = f"Done — {done}/{total} analyzed"
    if failed:
        summary += f", {len(failed)} failed"
    update_job(job_id, progress=1.0, message=summary)
    log_audit("analyze_missing_complete", resource=f"{total} songs", job_id=job_id,
              metadata={"done": done, "failed": len(failed)})
    return {"total": total, "done": done, "failed": failed, "success": True}


def task_scan_broken(job_id: str) -> Dict[str, Any]:
    """
    Read-only health scan of every library song — flags songs with no
    playable audio source, an audio file that fails to decode, or a
    corrupt meta.json/analysis.json. Deletes nothing; this backs the
    "Scan for broken songs" button on Library Atlas, whose results panel
    lets the user pick which flagged songs to actually remove via a
    separate POST /library/delete-batch call.

    Deliberately does NOT flag songs that simply haven't been analyzed
    yet (no meta.json/analysis.json at all) — see
    LibraryManager.check_song_health()'s docstring for why conflating
    "unanalyzed" with "broken" would be actively misleading here.
    """
    from scripts.core.library import get_library_manager

    mgr = get_library_manager()
    targets = [d.name for d in sorted(LIBRARY_DIR.iterdir()) if d.is_dir()]
    total = len(targets)
    broken: List[Dict[str, Any]] = []

    log_audit("scan_broken_start", resource=f"{total} songs", job_id=job_id)
    update_job(job_id, progress=0.01, message=f"Scanning {total} song(s) for damage…")

    # update_job() does a synchronous SQLite write + SSE emit under a shared
    # lock on every call. Each song here is a cheap file-existence/decode
    # probe (milliseconds), unlike task_analyze_missing's per-song work
    # (seconds), so calling update_job() once per song fires that write/SSE
    # path hundreds of times in a couple of seconds — a burst that visibly
    # locked up both the API and the browser tab during testing. Report
    # progress in batches instead; the actual scan work below is unthrottled.
    _PROGRESS_EVERY = max(1, total // 25)

    for i, name in enumerate(targets):
        if i % _PROGRESS_EVERY == 0 or i == total - 1:
            update_job(job_id, progress=round(min(0.99, (i + 1) / max(total, 1)), 3),
                       message=f"[{i + 1}/{total}] {name[:40]}")
        try:
            reasons = mgr.check_song_health(name)
            if reasons:
                broken.append({"name": name, "reasons": reasons})
        except Exception as exc:
            broken.append({"name": name, "reasons": [f"scan itself failed: {exc}"]})
            _log.warning(f"scan_broken: '{name}' scan errored (flagging as broken): {exc}")

    summary = f"Done — {len(broken)}/{total} broken song(s) found"
    update_job(job_id, progress=1.0, message=summary)
    log_audit("scan_broken_complete", resource=f"{total} songs", job_id=job_id,
              metadata={"total": total, "broken": len(broken)})
    return {"total": total, "broken": broken, "count": len(broken), "success": True}


def task_rebuild_index(job_id: str) -> Dict[str, Any]:
    """
    Rebuild the RAG music index for every song in the library.
    Progress is reported back to the job store in real time.
    """
    from scripts.core.music_index import get_index

    def _cb(frac: float, msg: str) -> None:
        update_job(job_id, progress=round(frac * 0.98, 3), message=msg)

    update_job(job_id, progress=0.01, message="Starting index rebuild…")
    stats = get_index().rebuild(progress_cb=_cb)
    update_job(job_id, progress=1.0, message=(
        f"Done — {stats['indexed']}/{stats['total']} songs indexed "
        f"in {stats['duration_sec']}s"
    ))
    return {"success": True, **stats}


def task_initialize_library(
    job_id: str,
    enhance: bool = True,
    model: Optional[str] = None,   # None = separation.model from the config
    delete_wav: bool = True,
    run_compress: bool = True,
    run_index: bool = True,
) -> Dict[str, Any]:
    """
    One-shot pipeline:
      1. Batch Demucs stem separation on all songs that lack stems
      2. Batch FLAC compression of all new WAV stems
      3. Rebuild the RAG music index

    Progress is mapped across three phases:
      0–65 %  →  stem separation
      65–85 % →  FLAC compression
      85–100% →  index rebuild
    """
    from scripts.core.music_index import get_index
    from scripts.core.stems import separate_song_stems

    STEMS = ("vocals", "drums", "bass", "other")

    # ── Count library before starting ────────────────────────────────────────
    try:
        _all_songs = [d.name for d in LIBRARY_DIR.iterdir() if d.is_dir()]
    except Exception:
        _all_songs = []
    log_audit("initialize_library_start", resource=f"{len(_all_songs)} songs", job_id=job_id,
              metadata={"enhance": enhance, "model": model, "run_compress": run_compress,
                        "run_index": run_index})

    # ── Phase 1: stem separation ──────────────────────────────────────────────
    songs_needing_stems = [
        d.name for d in sorted(LIBRARY_DIR.iterdir())
        if d.is_dir() and not all((d / f"{s}.wav").exists() or (d / f"{s}.flac").exists()
                                  for s in STEMS)
    ]
    total_split   = len(songs_needing_stems)
    split_done    = 0
    split_skipped = 0
    split_failed  = []

    update_job(job_id, progress=0.01,
               message=f"Phase 1/3 · Stem separation — {total_split} songs to process")

    for i, song_name in enumerate(songs_needing_stems):
        base_prog = 0.01 + 0.63 * (i / max(total_split, 1))
        update_job(job_id, progress=round(base_prog, 3),
                   message=f"[{i+1}/{total_split}] Demucs · {song_name[:42]}")
        try:
            result = separate_song_stems(song_name, enhance=enhance, model=model)
            if not result.success:
                # separate_song_stems() reports failure (e.g. Demucs exit
                # code, missing source audio) via StemResult.success rather
                # than raising — it must be checked explicitly. Previously
                # this branch was unreachable in the common failure case, so
                # every Demucs failure was silently counted as split_done
                # with split_failed staying at 0, even though no stem files
                # were ever produced.
                split_failed.append({"song": song_name, "error": result.error or "Unknown failure"})
                continue
            from scripts.api.task_modules.stems import _prune_after_split
            _prune_after_split(song_name)
            _index_upsert(song_name)
            split_done += 1
        except Exception as exc:
            split_failed.append({"song": song_name, "error": str(exc)})

    update_job(job_id, progress=0.64,
               message=f"Stem separation done — {split_done} split, {len(split_failed)} failed")

    # ── Phase 2: FLAC compression ─────────────────────────────────────────────
    compress_converted = 0
    compress_skipped   = 0
    compress_failed    = []

    if run_compress:
        songs_with_stems = [
            d.name for d in sorted(LIBRARY_DIR.iterdir())
            if d.is_dir() and any((d / f"{s}.wav").exists() for s in STEMS)
        ]
        total_compress = len(songs_with_stems)
        update_job(job_id, progress=0.65,
                   message=f"Phase 2/3 · FLAC compression — {total_compress} songs")

        for i, song_name in enumerate(songs_with_stems):
            prog = 0.65 + 0.19 * (i / max(total_compress, 1))
            update_job(job_id, progress=round(prog, 3),
                       message=f"[{i+1}/{total_compress}] Compressing · {song_name[:42]}")
            try:
                import soundfile as sf
                d = song_dir(song_name)
                did_compress = False
                for stem in STEMS:
                    wav_p  = d / f"{stem}.wav"
                    flac_p = d / f"{stem}.flac"
                    if not wav_p.exists() or flac_p.exists():
                        continue
                    data, sr = sf.read(str(wav_p), dtype="float32", always_2d=False)
                    sf.write(str(flac_p), data, sr, format="flac", subtype="PCM_24")
                    if delete_wav and flac_p.exists():
                        wav_p.unlink()
                    did_compress = True
                if did_compress:
                    compress_converted += 1
                else:
                    compress_skipped += 1
            except Exception as exc:
                compress_failed.append({"song": song_name, "error": str(exc)})

        update_job(job_id, progress=0.84,
                   message=f"Compression done — {compress_converted} compressed, "
                           f"{compress_skipped} skipped")

    # ── Phase 3: index rebuild ────────────────────────────────────────────────
    index_stats: Dict[str, Any] = {}
    if run_index:
        update_job(job_id, progress=0.85, message="Phase 3/3 · Rebuilding RAG index…")

        def _idx_cb(frac: float, msg: str) -> None:
            prog = 0.85 + 0.14 * frac
            update_job(job_id, progress=round(prog, 3), message=f"Index · {msg}")

        index_stats = get_index().rebuild(progress_cb=_idx_cb)

    update_job(job_id, progress=1.0,
               message=f"✅ Done — {split_done} stems split · {compress_converted} compressed · "
                       f"{index_stats.get('indexed', '?')} indexed")
    log_audit("initialize_library_complete", resource=f"{len(_all_songs)} songs", job_id=job_id,
              metadata={"split_done": split_done, "compress_converted": compress_converted,
                        "total_indexed": index_stats.get("indexed", 0)})
    return {
        "split_done":          split_done,
        "split_skipped":       split_skipped,
        "split_failed":        len(split_failed),
        "compress_converted":  compress_converted,
        "compress_skipped":    compress_skipped,
        "compress_failed":     len(compress_failed),
        "total_indexed":       index_stats.get("indexed", 0),
        "success":             True,
    }
