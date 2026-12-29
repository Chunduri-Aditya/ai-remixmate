"""
scripts/core/beat_tracker.py — Swappable beat tracking backend.

Provides a unified BeatResult / BeatTracker interface so the rest of the
codebase can switch between beat-tracking backends without touching analysis
logic.

Backends
--------
LibrosaBeatTracker (default)
    Wraps librosa.beat.beat_track().  Reliable, always available, but
    produces beat times only — no downbeats.  Downbeats are estimated by
    assuming the first beat in each bar of 4 is a downbeat (bar-aligned
    heuristic).  Accurate to ~1 bar but not sample-accurate.

BeatThisTracker
    Wraps the Beat This! model (Foscarin, Schlüter & Widmer, ISMIR 2024) — a transformer
    that achieves state-of-the-art downbeat accuracy on EDM and pop.
    Install: pip install beat-this
    Falls back gracefully to LibrosaBeatTracker if not installed.

Usage
-----
    from scripts.core.beat_tracker import get_tracker, BeatResult

    result = get_tracker("librosa").track(audio, sr)
    # or: get_tracker("beat_this").track(audio, sr)
    # or: get_tracker("auto").track(audio, sr)   # uses beat_this if available

    print(result.bpm, result.beat_times, result.downbeat_times)

Config integration
------------------
    The backend is read from config.yaml: analysis.beat_backend ("librosa" |
    "beat_this" | "auto").  Default is "auto".

    Call get_tracker() without arguments to use the configured backend.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass
class BeatResult:
    """
    Output of a beat-tracking pass.

    Attributes
    ----------
    beat_times : np.ndarray
        Times (seconds) of every detected beat, shape (N,).
    beat_frames : np.ndarray
        Same beats as STFT frame indices (hop_length=512 at SR), shape (N,).
        Used for librosa chroma sync and SSM construction.
    downbeat_times : np.ndarray
        Times (seconds) of beat 1 of each bar (downbeats), shape (M,).
        M ≈ N/4 for 4/4 time.  For LibrosaBeatTracker this is estimated
        from bar alignment; for BeatThisTracker it is model-predicted.
    bpm : float
        Estimated global tempo in BPM.
    sr : int
        Sample rate used during tracking.
    backend : str
        Which backend produced this result ("librosa" | "beat_this").
    """
    beat_times: np.ndarray
    beat_frames: np.ndarray
    downbeat_times: np.ndarray
    bpm: float
    sr: int = 44100
    backend: str = "librosa"

    def bar_duration(self) -> float:
        """Seconds per bar (assumes 4/4). Falls back to 120 BPM default when bpm is 0."""
        bpm = self.bpm if self.bpm > 0.0 else 120.0
        return 60.0 / bpm * 4.0

    def nearest_downbeat(self, time_s: float) -> float:
        """Return the downbeat time nearest to `time_s`."""
        if len(self.downbeat_times) == 0:
            # fallback: align to bar grid
            bar_dur = self.bar_duration()
            return round(time_s / bar_dur) * bar_dur
        diffs = np.abs(self.downbeat_times - time_s)
        return float(self.downbeat_times[int(np.argmin(diffs))])

    def nearest_downbeat_at_or_after(self, time_s: float) -> float:
        """Return the first downbeat at or after `time_s`."""
        if len(self.downbeat_times) == 0:
            bar_dur = self.bar_duration()
            n = int(np.ceil(time_s / bar_dur))
            return n * bar_dur
        future = self.downbeat_times[self.downbeat_times >= time_s - 0.05]
        if len(future) == 0:
            return float(self.downbeat_times[-1])
        return float(future[0])


# ---------------------------------------------------------------------------
# Octave-error correction
# ---------------------------------------------------------------------------

def resolve_bpm_octave(
    bpm: float,
    audio: np.ndarray,
    sr: int,
    hop_length: int = 512,
    lo: float = 70.0,
    hi: float = 180.0,
) -> float:
    """
    Disambiguate octave errors in a raw tempo estimate (e.g. 63.8 vs 127.6).

    docs/DJ_THEORY.md section 7 names this failure mode explicitly —
    "Octave errors (70 vs 140) require dedicated classifier branch" — and
    nothing in the codebase implemented it. This is that branch.

    Beat trackers' aggregate tempo estimate can lock onto a tempo exactly
    half or double the perceptually "correct" one even when the underlying
    beat/onset sequence is fine. We build the onset-strength autocorrelation
    and score each octave-neighbour candidate by how much periodic energy
    the autocorrelation has at that candidate's beat period.

    Raw autocorrelation peak-picking is itself octave-biased, though: for a
    cleanly periodic signal, the autocorrelation at 2x a true period is a
    real, valid peak too (shifting by two periods still aligns the signal
    with itself), and on low-noise material that peak can outscore the true
    period's. (Verified directly against a synthetic 120 BPM click track —
    raw peak-picking alone preferred the true-tempo candidate's autocorrelation
    score 61759 to its half-tempo neighbour's 78215, i.e. it would have
    "corrected" a *correct* reading into a wrong one.) This is the same
    reason librosa's own tempo estimator (`librosa.feature.tempo`) folds a
    log-normal prior around a typical tempo into its candidate scoring
    instead of pure peak-picking — we do the same: each candidate's
    autocorrelation score is weighted by a log-normal prior centered at
    122 BPM (a standard "typical dance music" center, same default order of
    magnitude as librosa's own `start_bpm=120`) with a 1-octave std. This
    only breaks ties/close calls — a candidate with much stronger raw
    evidence still wins over a merely prior-favoured one.

    This only adjusts the scalar BPM. The trackers bring their beat times to the
    same octave with `beats_at_octave`, so four beats stay one bar at this BPM.
    """
    if bpm is None or not np.isfinite(bpm) or bpm <= 0:
        return 120.0

    candidates = {bpm}
    c = bpm
    while c > lo / 2.0:
        c /= 2.0
        candidates.add(c)
    c = bpm
    while c < hi * 2.0:
        c *= 2.0
        candidates.add(c)

    prior_center_bpm = 122.0
    prior_std_octaves = 1.0

    def prior_weight(candidate_bpm: float) -> float:
        log_ratio_octaves = np.log2(candidate_bpm / prior_center_bpm)
        return float(np.exp(-0.5 * (log_ratio_octaves / prior_std_octaves) ** 2))

    try:
        import librosa

        onset_env = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=hop_length)
        ac = librosa.autocorrelate(onset_env)
        if len(ac) > 0:
            ac[0] = 0.0  # ignore the trivial zero-lag peak
        frame_rate = sr / hop_length

        def raw_score(candidate_bpm: float) -> float:
            period_frames = int(round(frame_rate * 60.0 / candidate_bpm))
            if period_frames <= 0 or period_frames >= len(ac):
                return 0.0
            window_lo = max(1, period_frames - 1)
            window_hi = min(len(ac) - 1, period_frames + 1)
            return float(np.max(ac[window_lo:window_hi + 1]))

        scored = [(raw_score(c) * prior_weight(c), c) for c in candidates]
        best_score = max(s for s, _ in scored)
        if best_score <= 0.0:
            return float(bpm)

        tied = [c for s, c in scored if s >= best_score * 0.95]
        in_range = [c for c in tied if lo <= c <= hi]
        resolved = float(in_range[0]) if in_range else float(min(tied, key=lambda c: abs(c - bpm)))

        if abs(resolved - bpm) > 1.0:
            log.info(
                "[beat_tracker] Octave-corrected BPM %.1f → %.1f (autocorrelation evidence)",
                bpm, resolved,
            )
        return resolved
    except Exception as exc:
        log.debug("[beat_tracker] resolve_bpm_octave autocorrelation failed (%s) — blind fold", exc)
        folded = bpm
        while folded > hi:
            folded /= 2.0
        while folded < lo:
            folded *= 2.0
        return float(folded)


def beats_at_octave(beat_times: np.ndarray, bpm: float) -> np.ndarray:
    """
    Beat times at the octave of `bpm`.

    When the octave correction doubled the tempo the tracker followed, a beat is
    added halfway between each pair; when it halved it, every other beat goes.
    Beats that already run at `bpm` come back unchanged.
    """
    times = np.asarray(beat_times, dtype=np.float64)
    if len(times) < 2 or bpm <= 0:
        return times
    octaves = int(round(np.log2(bpm * float(np.median(np.diff(times))) / 60.0)))
    for _ in range(octaves):
        times = np.sort(np.concatenate([times, (times[1:] + times[:-1]) / 2.0]))
    for _ in range(-octaves):
        times = times[::2]
    return times


def refine_bpm_from_beats(
    beat_times: np.ndarray,
    fallback_bpm: float,
    *,
    frame_s: float = 0.0,
    min_intervals: int = 8,
    max_disagreement: float = 0.08,
) -> float:
    """
    Refine a scalar tempo from the detected beat times.

    librosa's scalar tempo sits on the autocorrelation lag grid
    60 * sr / (hop * lag): at sr 44100 and hop 512 a true 124 BPM reads
    123.05. The beat times follow the real onsets, so the mean of the inlier
    inter beat intervals recovers the true tempo. The median does not: the
    intervals alternate between two neighbouring frame counts and the median
    lands on one of them, which is the same grid value again.

    Intervals farther than max(10 percent of the median, 1.5 frames) from the
    median (missed or doubled beats) are dropped. Returns `fallback_bpm` when
    fewer than `min_intervals` inliers remain, when under half the intervals
    are inliers, or when the refined value differs from `fallback_bpm` by more
    than `max_disagreement` (relative). Only the scalar changes; beat times
    are not touched.
    """
    times = np.asarray(beat_times, dtype=np.float64).ravel()
    ibi = np.diff(times)
    ibi = ibi[np.isfinite(ibi) & (ibi > 0)]
    if len(ibi) < min_intervals:
        return fallback_bpm
    med = float(np.median(ibi))
    tol = max(0.10 * med, 1.5 * frame_s)
    inliers = ibi[np.abs(ibi - med) <= tol]
    if len(inliers) < min_intervals or len(inliers) < 0.5 * len(ibi):
        return fallback_bpm
    refined = 60.0 / float(np.mean(inliers))
    if not np.isfinite(refined) or refined <= 0:
        return fallback_bpm
    if fallback_bpm > 0 and abs(refined / fallback_bpm - 1.0) > max_disagreement:
        return fallback_bpm
    return float(refined)


# ---------------------------------------------------------------------------
# Backend implementations
# ---------------------------------------------------------------------------

class LibrosaBeatTracker:
    """
    Beat tracker using librosa.beat.beat_track().

    Downbeats are estimated: the first beat of the music is taken as beat 1 of
    a bar, then every 4th beat. That is right for music that opens on beat 1; a
    pickup before bar 1 shifts every bar.
    """

    def track(self, audio: np.ndarray, sr: int, hop_length: int = 512) -> BeatResult:
        try:
            import librosa
        except ImportError as e:
            raise ImportError("librosa is required for LibrosaBeatTracker") from e

        tempo, beat_frames = librosa.beat.beat_track(
            y=audio, sr=sr, hop_length=hop_length, trim=False
        )
        raw_bpm = float(np.atleast_1d(tempo)[0])
        beat_frames = np.asarray(beat_frames, dtype=np.int64)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)
        # The scalar sits on librosa's lag grid; refine it from the beat
        # intervals first, then run the octave correction on the result.
        refined_bpm = refine_bpm_from_beats(beat_times, raw_bpm, frame_s=hop_length / sr)
        bpm = resolve_bpm_octave(refined_bpm, audio, sr, hop_length=hop_length)

        # librosa carries the beat back into the silence before the music. Bars
        # are counted from the first beat, so drop beats that come more than a
        # quarter beat before the first sample above -40 dB of the peak.
        level = np.abs(audio)
        music_start = int(np.argmax(level > 0.01 * level.max())) / sr if level.size else 0.0
        first = int(np.searchsorted(beat_times, music_start - 0.25 * 60.0 / max(bpm, 1.0)))
        beat_frames, beat_times = beat_frames[first:], beat_times[first:]

        on_grid = beats_at_octave(beat_times, bpm)
        if len(on_grid) != len(beat_times):
            beat_times = on_grid
            beat_frames = np.round(beat_times * sr / hop_length).astype(np.int64)

        # Estimate downbeats: every 4th beat starting at index 0
        downbeat_indices = beat_frames[::4]
        downbeat_times = librosa.frames_to_time(downbeat_indices, sr=sr, hop_length=hop_length)

        log.debug(
            "[beat_tracker:librosa] %.1f BPM | %d beats | %d downbeats (estimated)",
            bpm, len(beat_times), len(downbeat_times),
        )
        return BeatResult(
            beat_times=beat_times,
            beat_frames=beat_frames,
            downbeat_times=downbeat_times,
            bpm=bpm,
            sr=sr,
            backend="librosa",
        )


class BeatThisTracker:
    """
    Beat tracker using Beat This! (Foscarin, Schlüter & Widmer, ISMIR 2024).

    Produces *model-predicted* downbeats — not just bar-aligned heuristics.
    Requires: pip install beat-this (~50 MB model, ~1s inference per 3min clip)

    Falls back to LibrosaBeatTracker if beat_this is not installed.
    """

    def track(self, audio: np.ndarray, sr: int, **_) -> BeatResult:
        try:
            from beat_this.inference import Audio2Beats  # type: ignore
        except ImportError:
            log.warning(
                "[beat_tracker] beat-this not installed — falling back to librosa. "
                "Install with: pip install beat-this"
            )
            return LibrosaBeatTracker().track(audio, sr)

        try:
            # dbn=True would need madmom, which beat-this does not install.
            predictor = Audio2Beats(device="cpu", dbn=False)
            beats_arr, downbeats_arr = predictor(audio.astype(np.float32), sr)

            beat_times = np.asarray(beats_arr, dtype=np.float64)
            downbeat_times = np.asarray(downbeats_arr, dtype=np.float64)

            # Compute BPM from median beat interval
            if len(beat_times) > 1:
                intervals = np.diff(beat_times)
                bpm = float(60.0 / np.median(intervals))
                bpm = resolve_bpm_octave(bpm, audio, sr, hop_length=512)
                beat_times = beats_at_octave(beat_times, bpm)
                downbeat_times = beats_at_octave(downbeat_times, bpm / 4.0)
            else:
                bpm = 120.0

            # Convert beat times to frames (hop_length=512) for chroma sync compat
            hop_length = 512
            beat_frames = np.round(beat_times * sr / hop_length).astype(np.int64)

            log.info(
                "[beat_tracker:beat_this] %.1f BPM | %d beats | %d downbeats (model)",
                bpm, len(beat_times), len(downbeat_times),
            )
            return BeatResult(
                beat_times=beat_times,
                beat_frames=beat_frames,
                downbeat_times=downbeat_times,
                bpm=bpm,
                sr=sr,
                backend="beat_this",
            )
        except Exception as exc:
            log.warning(
                "[beat_tracker] beat-this inference failed (%s) — falling back to librosa",
                exc,
            )
            return LibrosaBeatTracker().track(audio, sr)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_tracker(backend: str = "auto") -> LibrosaBeatTracker | BeatThisTracker:
    """
    Return a beat tracker for the given backend name.

    Parameters
    ----------
    backend : str
        "librosa"  — always use LibrosaBeatTracker
        "beat_this" — always use BeatThisTracker (falls back if not installed)
        "auto"     — use BeatThisTracker if available, else librosa

    Returns
    -------
    A tracker with a .track(audio, sr) → BeatResult interface.
    """
    if backend == "librosa":
        return LibrosaBeatTracker()
    if backend == "beat_this":
        return BeatThisTracker()
    if backend == "auto":
        try:
            import beat_this  # noqa: F401
            log.debug("[beat_tracker] Auto-selected: beat_this")
            return BeatThisTracker()
        except ImportError:
            log.debug("[beat_tracker] Auto-selected: librosa (beat-this not installed)")
            return LibrosaBeatTracker()
    raise ValueError(f"Unknown beat_tracker backend: {backend!r}. Use 'librosa', 'beat_this', or 'auto'.")


def get_configured_tracker() -> LibrosaBeatTracker | BeatThisTracker:
    """
    Return the tracker configured in config.yaml (analysis.beat_backend).
    Falls back to "auto" if config is unavailable.
    """
    try:
        from scripts.core.config import cfg
        backend = getattr(getattr(cfg, "analysis", None), "beat_backend", "auto")
    except Exception:
        backend = "auto"
    return get_tracker(backend)
