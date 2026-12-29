"""
scripts/core/dj_engine.py — DJ-style transition rendering for AI RemixMate.

This module implements the rendering phase of DJ-style transitions:

  TRANSITION RENDERER — apply the planned EQ curves to the actual audio
                        and produce the final crossfade.

For analysis and planning, see dj_analysis.py which provides:
  - PHRASE DETECTION (SongStructure, analyze_structure)
  - SECTION ANALYSIS (Section, _label_sections)
  - TRANSITION PLANNING (TransitionPlan, plan_transition)

Architecture note:
  Analysis (dj_analysis.py) works on raw audio (with librosa) to produce
  metadata SongStructure and TransitionPlan objects. Rendering (this module)
  applies those plans to the audio samples using scipy/numpy DSP.

Usage:
  from scripts.core.dj_engine import DJEngine
  from scripts.core.dj_analysis import analyze_structure, plan_transition

  # Analyse downloaded audio
  structure_a = analyze_structure(vocals_a, sr)
  structure_b = analyze_structure(instrumentals_b, sr)

  # Plan the transition
  plan = plan_transition(structure_a, structure_b)
  print(f"Mix at bar {plan.exit_bar_a}, overlap {plan.transition_bars} bars")

  # Render
  engine = DJEngine()
  mix = engine.render(vocals_a, instrumentals_b, plan, sr)
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from scripts.core.dj_analysis import (
    _CLASH_SCORE,
    TransitionPlan,
    analyze_structure,
)

# Re-export data structures and analysis functions for backward compatibility
from scripts.core.dj_analysis import (
    Section as Section,
)
from scripts.core.dj_analysis import (
    SongStructure as SongStructure,
)
from scripts.core.dj_analysis import (
    plan_transition as plan_transition,
)

# Mastering utilities — used for per-stem LUFS normalization in render_stem_blend()
from scripts.core.mastering import (
    load_stem_targets,
    normalize_stems_to_corpus_targets,
)

# Masking-aware multiband EQ (mids/highs only) — see render_stem_blend()'s use
# of unmask_stem_pair(). Imported defensively: this is an additive feature on
# top of the proven bass-clash fix below, so a missing/broken dependency here
# must degrade to "skip the new EQ", never break rendering entirely.
try:
    from scripts.core.spectral_mixing import unmask_stem_pair
except Exception:
    unmask_stem_pair = None

# _analyze_impl was renamed to analyze_structure during the dj_analysis module split.
# This alias preserves backward compatibility for all existing callers.
_analyze_impl = analyze_structure

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config (for rendering only)
# ---------------------------------------------------------------------------

try:
    from scripts.core.config import cfg as _cfg
    # "Strength" (S) in Hafezi & Reiss (2015) Eq.(2): B = -2**S * M. Default 0
    # attenuates exactly as much masking as is detected; raise to duck harder,
    # lower (negative) to duck more gently. See scripts/core/spectral_mixing.py.
    # masking_eq_enabled is the explicit kill switch for A/B-ing renders
    # against the pre-masking-EQ baseline.
    _MASKING_EQ_ENABLED: bool = bool(getattr(getattr(_cfg, "dj", None), "masking_eq_enabled", True))
    _MASKING_EQ_STRENGTH: float = getattr(getattr(_cfg, "dj", None), "masking_eq_strength", 0.0)
    _MASKING_EQ_MAX_ATTEN_DB: float = getattr(getattr(_cfg, "dj", None), "masking_eq_max_atten_db", 6.0)
except Exception:
    _MASKING_EQ_ENABLED = True
    _MASKING_EQ_STRENGTH = 0.0
    _MASKING_EQ_MAX_ATTEN_DB = 6.0


# ---------------------------------------------------------------------------
# DSP helpers (rendering support)
# ---------------------------------------------------------------------------

def _butter_highpass(cutoff_hz: float, sr: int, order: int = 4) -> Tuple:
    """Return scipy butter high-pass filter coefficients."""
    try:
        from scipy.signal import butter
        nyq = sr / 2.0
        normal_cutoff = max(0.001, min(0.999, cutoff_hz / nyq))
        return butter(order, normal_cutoff, btype="high", analog=False)
    except ImportError:
        return None, None


def _butter_lowpass(cutoff_hz: float, sr: int, order: int = 4) -> Tuple:
    """Return scipy butter low-pass filter coefficients."""
    try:
        from scipy.signal import butter
        nyq = sr / 2.0
        normal_cutoff = max(0.001, min(0.999, cutoff_hz / nyq))
        return butter(order, normal_cutoff, btype="low", analog=False)
    except ImportError:
        return None, None


def _apply_filter(audio: np.ndarray, b, a) -> np.ndarray:
    """Apply a scipy filter to audio; return input unchanged if scipy absent."""
    if b is None or a is None:
        return audio
    try:
        from scipy.signal import lfilter
        return lfilter(b, a, audio).astype(audio.dtype)
    except Exception:
        return audio


def _stem_bass_ramp(
    stem_a_bass: np.ndarray,
    stem_b_bass: np.ndarray,
    swap_sample: int,
    ramp_samples: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    True stem-level bass muting at the phrase boundary (Stage 2C).

    Replaces the IIR low-shelf approximation used in render() with a direct
    sample-domain operation on the actual Demucs bass stems.

    Behaviour
    ---------
    Song A bass:
        Tapers from 1.0 → 0.0 over the ``ramp_samples`` window ending at
        ``swap_sample``.  Hard zero after ``swap_sample``.  This prevents
        A's sub-bass from rumbling under B's incoming track.

    Song B bass:
        Hard zero before ``swap_sample``.  Tapers from 0.0 → 1.0 over the
        ``ramp_samples`` window starting at ``swap_sample``.

    A cosine taper is used (Hann window half) rather than linear to avoid the
    audible "ramp click" that linear fades produce on sustained bass notes.

    Parameters
    ----------
    stem_a_bass : np.ndarray, shape (N,)
        Bass stem for Song A over the full transition window.
    stem_b_bass : np.ndarray, shape (N,)
        Bass stem for Song B over the full transition window.
    swap_sample : int
        Sample index inside the transition window where bass ownership transfers.
        Must be in [0, min(len(a), len(b))].
    ramp_samples : int
        Width of the cosine taper in samples.  0 → hard instantaneous swap
        (useful for testing or very short transitions).  Default 0.
        A reasonable value is int(0.1 * sr) — 100 ms at 44.1 kHz.

    Returns
    -------
    (ducked_a, ducked_b) : Tuple[np.ndarray, np.ndarray]
        Modified bass stems ready to be added into the transition mix.
    """
    n_a = len(stem_a_bass)
    n_b = len(stem_b_bass)
    swap_sample = max(0, min(swap_sample, min(n_a, n_b)))
    ramp_samples = max(0, min(ramp_samples, min(swap_sample, n_a - swap_sample, n_b - swap_sample)))

    ducked_a = np.zeros_like(stem_a_bass)
    ducked_b = np.zeros_like(stem_b_bass)

    # Song A: region before the ramp → full level; ramp → cosine taper → zero
    if ramp_samples > 0:
        ramp_start = max(0, swap_sample - ramp_samples)
        # Pre-ramp: full
        ducked_a[:ramp_start] = stem_a_bass[:ramp_start]
        # Ramp: cos taper 1 → 0
        actual_ramp = swap_sample - ramp_start
        if actual_ramp > 0:
            taper = (np.cos(np.linspace(0.0, np.pi / 2.0, actual_ramp)) ** 2).astype(np.float32)
            ducked_a[ramp_start:swap_sample] = stem_a_bass[ramp_start:swap_sample] * taper
        # After swap: stays zero (already initialised)
    else:
        # Hard cut: everything before swap at full level
        ducked_a[:swap_sample] = stem_a_bass[:swap_sample]

    # Song B: zero before swap; ramp after swap → full level
    if ramp_samples > 0:
        ramp_end = min(n_b, swap_sample + ramp_samples)
        # Ramp: cos taper 0 → 1
        actual_ramp = ramp_end - swap_sample
        if actual_ramp > 0:
            taper = (np.sin(np.linspace(0.0, np.pi / 2.0, actual_ramp)) ** 2).astype(np.float32)
            ducked_b[swap_sample:ramp_end] = stem_b_bass[swap_sample:ramp_end] * taper
        # Post-ramp: full
        ducked_b[ramp_end:] = stem_b_bass[ramp_end:]
    else:
        # Hard cut: everything from swap onward at full level
        ducked_b[swap_sample:] = stem_b_bass[swap_sample:]

    return ducked_a, ducked_b


# ---------------------------------------------------------------------------
# Numeric guard helpers — single chokepoint for render-path inputs
# ---------------------------------------------------------------------------

# Stretch ratios outside this band are either mis-detected BPM or numeric
# garbage.  librosa will happily waste minutes of CPU (or crash) on them.
_MIN_STRETCH = 0.5   # B is at most 2× faster than A
_MAX_STRETCH = 2.0   # B is at most 2× slower than A


def _safe_ratio(ratio: float) -> float:
    """Clamp a time-stretch ratio to a musically sane, finite band.

    Guards against 0, negative, NaN, and inf — any of which corrupts the
    render. Out-of-band values are clamped (not raised) so a single bad BPM
    detection degrades gracefully to a 'close enough' mix instead of failing
    the whole job.
    """
    if ratio is None or not math.isfinite(ratio) or ratio <= 0.0:
        return 1.0
    return float(min(max(ratio, _MIN_STRETCH), _MAX_STRETCH))


# Closer to 1 than this and B is left alone. 0.2 percent keeps two songs of the
# same tempo out of the phase vocoder; over a 16 bar window it is 64 ms at most.
_NO_STRETCH_BAND = 0.002


def _effective_ratio(ratio: float) -> float:
    """The rate `_time_stretch` really applies: 1.0 inside the no stretch band.

    Every index into stretched audio must divide by this value, never by the
    planned ratio, or a cue point moves when the stretch was skipped.
    """
    ratio = _safe_ratio(ratio)
    return 1.0 if abs(ratio - 1.0) < _NO_STRETCH_BAND else ratio


def _safe_bpm(bpm: float, default: float = 120.0) -> float:
    """Return a finite, positive BPM, falling back to `default`."""
    if bpm is None or not math.isfinite(bpm) or bpm <= 0.0:
        return default
    return float(bpm)


def _phase_vocoder(audio: np.ndarray, rate: float, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """
    Phase vocoder with identity phase locking (Laroche and Dolson, 1999).

    librosa's phase vocoder advances every frequency bin on its own, so bins
    that belong to one sound drift apart: about 3 dB of level is lost per pass
    and drum hits smear by up to 40 ms. Here only the spectral peaks advance,
    and each other bin keeps its phase relative to the nearest peak.
    """
    import librosa

    spec = librosa.stft(audio, n_fft=n_fft, hop_length=hop)
    n_bins, n_frames = spec.shape
    mag   = np.pad(np.abs(spec), ((0, 0), (0, 2)))
    phase = np.pad(np.angle(spec), ((0, 0), (0, 2)))
    bins  = np.arange(n_bins)
    omega = 2.0 * np.pi * hop * bins / n_fft          # expected phase advance per hop
    steps = np.arange(0, n_frames, rate)
    out   = np.empty((n_bins, len(steps)), dtype=np.complex64)
    acc   = phase[:, 0]                               # accumulated output phase

    for t, step in enumerate(steps):
        i = int(step)
        m = (1.0 - (step - i)) * mag[:, i] + (step - i) * mag[:, i + 1]
        peaks = np.flatnonzero((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:])) + 1
        if len(peaks):
            nearest = peaks[np.searchsorted((peaks[1:] + peaks[:-1] + 1) // 2, bins, side="right")]
            acc = acc[nearest] + phase[:, i] - phase[nearest, i]
        out[:, t] = m * np.exp(1j * acc)
        advance = phase[:, i + 1] - phase[:, i] - omega
        acc = acc + omega + advance - 2.0 * np.pi * np.round(advance / (2.0 * np.pi))

    return librosa.istft(out, n_fft=n_fft, hop_length=hop, length=int(round(len(audio) / rate)))


def _time_stretch(audio: np.ndarray, ratio: float, semitones: float = 0.0) -> np.ndarray:
    """
    Change tempo by ratio and pitch by semitones, in one phase vocoder pass.
    ratio > 1.0 → speed up (higher BPM); ratio < 1.0 → slow down.
    Returns input unchanged if ratio is within _NO_STRETCH_BAND of 1.0 and
    semitones is 0.
    """
    raw = ratio
    ratio = _safe_ratio(ratio)
    if raw != ratio and raw is not None and math.isfinite(raw):
        # Distinguish a routine clamp from one that hugs the boundary —
        # the latter is the signature of a BPM octave error (a true ~2x
        # tempo mismatch lands the raw ratio right at/past 0.5 or 2.0,
        # not somewhere in the middle of the band). REMIX_QUALITY_INSIGHTS.md
        # finding #3: previously nothing upstream flagged *why* a ratio hit
        # the ceiling, only that it did.
        near_boundary = raw <= _MIN_STRETCH * 1.1 or raw >= _MAX_STRETCH * 0.9
        if near_boundary:
            log.warning(
                "Clamped stretch ratio %.3f → %.3f — hugs the safety boundary, "
                "likely a BPM octave-detection error rather than a real tempo "
                "mismatch (see REMIX_QUALITY_INSIGHTS.md #2/#3)",
                raw, ratio,
            )
        else:
            log.info("Clamped stretch ratio %.3f → %.3f", raw, ratio)
    ratio = _effective_ratio(ratio)
    if ratio == 1.0 and semitones == 0.0:
        return audio
    try:
        import librosa
        # Stretch by the pitch factor as well, then resample back: the
        # resampling moves the pitch and restores the length the ratio asks for.
        pitch = 2.0 ** (semitones / 12.0)
        out = _phase_vocoder(audio, ratio / pitch)
        if semitones != 0.0:
            out = librosa.resample(out, orig_sr=44100.0 * pitch, target_sr=44100.0)
        return out.astype(np.float32)
    except Exception as e:
        log.warning("Time stretch failed (ratio=%.3f): %s", ratio, e)
        return audio


# ---------------------------------------------------------------------------
# Smart transition effects
# ---------------------------------------------------------------------------

def _apply_echo_out(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    decay: float = 0.4,
    n_echoes: int = 4,
) -> np.ndarray:
    """
    Add beat-sync'd ping-pong delay echoes to signal Song A is closing.

    Each echo is placed one beat apart and attenuated by `decay` per step,
    creating a natural "DJ echo throw" effect at the end of the outgoing track.

    Args:
        bpm:      Tempo of the outgoing track (controls echo spacing).
        decay:    Amplitude decay factor per echo (0.4 ≈ −8 dB/echo).
        n_echoes: Number of echo repetitions (default 4 = one bar at 4/4).
    """
    if bpm <= 0 or len(audio) == 0:
        return audio
    beat_samples = int(sr * 60.0 / bpm)
    result = audio.astype(np.float32).copy()
    for i in range(1, n_echoes + 1):
        delay = i * beat_samples
        gain  = decay ** i
        if delay < len(result):
            result[delay:] += audio[:len(result) - delay] * gain
    peak = float(np.abs(result).max())
    if peak > 1.0:
        result /= peak
    return result


def _apply_filter_sweep(
    audio: np.ndarray,
    sr: int,
    direction: str = "out",
    start_hz: float = 18000.0,
    end_hz: float = 300.0,
    num_chunks: int = 32,
) -> np.ndarray:
    """
    Sweep a low-pass filter cutoff across the entire audio clip.

    direction='out': cutoff closes (start_hz → end_hz), darkening the sound
                     as Song A exits (classic "filter out" DJ technique).
    direction='in':  cutoff opens (end_hz → start_hz), brightening Song B
                     as it enters.
    """
    try:
        from scipy.signal import butter, lfilter
    except ImportError:
        return audio

    n = len(audio)
    if n < 512:
        return audio

    if direction == "in":
        start_hz, end_hz = end_hz, start_hz

    chunk_size = max(128, n // num_chunks)
    out = np.empty_like(audio)
    nyq = sr / 2.0

    pos = 0
    chunk_idx = 0
    while pos < n:
        t = chunk_idx / max(num_chunks - 1, 1)
        cutoff = float(np.clip((start_hz + t * (end_hz - start_hz)) / nyq, 0.001, 0.999))
        end    = min(pos + chunk_size, n)
        try:
            b, a = butter(2, cutoff, btype="low")
            out[pos:end] = lfilter(b, a, audio[pos:end]).astype(np.float32)
        except Exception:
            out[pos:end] = audio[pos:end]
        pos        += chunk_size
        chunk_idx  += 1

    return out.astype(np.float32)


def _apply_reverb_tail(
    audio: np.ndarray,
    sr: int,
    reverb_time: float = 1.2,
    wet: float = 0.25,
    seed: int = 42,
) -> np.ndarray:
    """
    Add a simple diffuse-reverb tail to the audio.

    Uses a decaying noise impulse response (a reasonable approximation of
    a large room/hall). The wet/dry mix keeps the original transients clear
    while adding a sense of space as Song A fades out.

    Args:
        reverb_time: RT60 approximation in seconds (default 1.2 s).
        wet:         Wet/dry mix 0–1 (default 0.25 = 25 % reverb).
        seed:        RNG seed for reproducibility.
    """
    try:
        from scipy.signal import fftconvolve
    except ImportError:
        return audio

    rng    = np.random.default_rng(seed)
    ir_len = int(sr * reverb_time)
    ir     = rng.standard_normal(ir_len).astype(np.float64)
    ir    *= np.exp(-3.0 * np.arange(ir_len) / ir_len)
    ir    /= np.abs(ir).max() + 1e-10

    wet_sig = fftconvolve(audio.astype(np.float64), ir, mode="full")
    wet_sig = wet_sig[:len(audio)].astype(np.float32)

    result = audio * (1.0 - wet) + wet_sig * wet
    peak   = float(np.abs(result).max())
    if peak > 1.0:
        result /= peak
    return result.astype(np.float32)


def _apply_exit_effect(audio: np.ndarray, sr: int, bpm: float, effect: str) -> np.ndarray:
    """Song A's window with the named effect; any other name leaves it as it is."""
    if effect == "echo":
        return _apply_echo_out(audio, sr, bpm)
    if effect == "filter":
        return _apply_filter_sweep(audio, sr, direction="out")
    if effect == "reverb":
        return _apply_reverb_tail(audio, sr)
    return audio


# ---------------------------------------------------------------------------
# Stem-aware mixing helpers
# ---------------------------------------------------------------------------

_STEM_NAMES = ("vocals", "drums", "bass", "other")


def _load_stem(stem_dir: "Path", stem: str, sr: int) -> "Optional[np.ndarray]":
    """
    Load a stem audio file from a song directory.
    Prefers FLAC (compressed, lossless) over WAV.
    Returns mono float32 array, or None if not found.
    """
    try:
        from pathlib import Path as _Path

        import soundfile as sf
        d = _Path(stem_dir)
        for ext in (".flac", ".wav"):
            p = d / f"{stem}{ext}"
            if p.exists():
                data, file_sr = sf.read(str(p), dtype="float32", always_2d=False)
                if data.ndim > 1:
                    data = data.mean(axis=1)
                # Resample if necessary
                if file_sr != sr:
                    try:
                        from scripts.core.gpu import gpu_resample
                        data = gpu_resample(data, orig_sr=file_sr, target_sr=sr)
                    except (ImportError, Exception):
                        try:
                            import librosa
                            data = librosa.resample(data, orig_sr=file_sr, target_sr=sr)
                        except Exception:
                            pass
                return data.astype(np.float32)
    except Exception as exc:
        log.debug("_load_stem %s/%s: %s", stem_dir, stem, exc)
    return None


def _stem_features(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Compute a compact 5-dim feature vector for stem similarity comparison:
      [rms_norm, centroid_norm, zcr, beat_strength, spectral_flatness]

    All dims are in [0,1].  Used for cosine similarity between two stems.
    """
    feats = np.zeros(5, dtype=np.float32)
    if audio is None or len(audio) == 0:
        return feats
    # Use at most 30 s for speed
    clip = audio[:sr * 30] if len(audio) > sr * 30 else audio
    try:
        import librosa

        # RMS energy (normalised to [0,1] using a reference of 0.1)
        rms = float(np.sqrt(np.mean(clip ** 2)))
        feats[0] = float(np.clip(rms / 0.10, 0, 1))

        # Spectral centroid (norm to 8 kHz)
        try:
            from scripts.core.gpu import gpu_stft
            S = np.abs(gpu_stft(clip))
        except (ImportError, Exception):
            S = np.abs(librosa.stft(clip))
        feats[1] = float(np.clip(
            np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)) / 8000.0, 0, 1
        ))

        # Zero-crossing rate (norm, typical speech ≈ 0.05)
        feats[2] = float(np.clip(
            np.mean(librosa.feature.zero_crossing_rate(clip)) / 0.10, 0, 1
        ))

        # Beat strength
        onset_env = librosa.onset.onset_strength(y=clip, sr=sr)
        _, beats  = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
        if len(beats) >= 4:
            feats[3] = float(np.clip(
                np.mean(onset_env[beats]) / (np.max(onset_env) + 1e-8), 0, 1
            ))
        else:
            feats[3] = 0.3

        # Spectral flatness (0 = tonal, 1 = noise-like)
        feats[4] = float(np.clip(
            np.mean(librosa.feature.spectral_flatness(S=S)), 0, 1
        ))
    except Exception:
        pass
    return feats


def _stem_similarity(stem_a: "Optional[np.ndarray]",
                     stem_b: "Optional[np.ndarray]",
                     sr: int) -> float:
    """
    Cosine similarity between two stem feature vectors.
    Returns a value in [0, 1]:
      > 0.75  → stems sound similar → use extended blend
      0.40-0.75 → moderate similarity → standard crossfade
      < 0.40  → stems are very different → sharp handoff
    """
    if stem_a is None or stem_b is None:
        return 0.5   # unknown → neutral
    fa = _stem_features(stem_a, sr)
    fb = _stem_features(stem_b, sr)
    na, nb = np.linalg.norm(fa), np.linalg.norm(fb)
    if na < 1e-8 or nb < 1e-8:
        return 0.5
    return float(np.clip(np.dot(fa, fb) / (na * nb), 0.0, 1.0))


def _extract_rhythmic_loop(
    audio: np.ndarray,
    bpm: float,
    sr: int,
    bars: int = 2,
) -> np.ndarray:
    """
    Extract the last ``bars`` bars from ``audio`` and return them as a
    loopable segment.

    This is the "loop extension" the DJ uses when holding a drum pattern
    while the next song fades in — the outgoing drum loop keeps playing
    cleanly on the bar grid instead of stopping abruptly.
    """
    bpm = _safe_bpm(bpm)
    bar_samples  = int(round(sr * 60.0 / bpm * 4))
    loop_samples = bars * bar_samples
    if len(audio) < loop_samples:
        # Not enough audio — tile what we have
        repeats = int(np.ceil(loop_samples / max(len(audio), 1)))
        return np.tile(audio, repeats)[:loop_samples].astype(np.float32)
    return audio[-loop_samples:].astype(np.float32)



def _clamp_entry_sample(entry_sample: int, track_len: int, trans_samples: int,
                        sr: int, bar_samples: float, context: str = "render") -> int:
    """Clamp Song B's entry so a full transition window of B still exists.

    Clamping only to ``len - 1`` leaves a 1-sample slice plus zero padding when
    the plan puts the entry near the end of B: the incoming track is absent for
    the whole second half and the transition renders into silence, with no
    error and no warning. Back the entry up by whole bars, so B stays on its bar
    grid, until ``trans_samples`` of material fit, and say so in the log. Only
    when no whole bar step fits does the entry leave the grid.

    plan_transition() snaps entries to phrase boundaries and normally avoids
    this, so a clamp here means an externally supplied or hand-edited plan.
    """
    if trans_samples <= 0 or track_len <= 0:
        return 0
    latest = track_len - trans_samples
    if latest < 0:
        log.warning(
            "[%s] Song B (%.2fs) is shorter than the %.2fs transition; "
            "entering at 0 — the transition will run past the end of B.",
            context, track_len / sr, trans_samples / sr,
        )
        return 0
    if entry_sample > latest:
        bars_back = math.ceil((entry_sample - latest) / bar_samples)
        on_grid = int(round(entry_sample - bars_back * bar_samples))
        backed_up = on_grid if 0 <= on_grid <= latest else latest
        log.warning(
            "[%s] entry_time_b lands %.2fs past the last position that fits a "
            "%.2fs transition; backing the entry up to %.2fs so Song B is "
            "actually audible.",
            context, (entry_sample - latest) / sr,
            trans_samples / sr, backed_up / sr,
        )
        return backed_up
    return max(0, entry_sample)


def _stepped_crossfade_curves(trans_samples: int, steps: int) -> tuple:
    """
    Beat-quantized staircase crossfade: A steps down and B steps up in equal
    increments, holding each level for one beat instead of sweeping smoothly.

    The increments are equal in POWER, not in amplitude. Two different songs are
    uncorrelated, so their powers add during the overlap: equal amplitude steps
    would put both curves at 0.5 mid-transition, summing to 0.5 power — an
    audible −3.01 dB dip in the middle of every transition. That is the
    equal-gain mistake `TestEqualPowerCrossfade` in tests/test_behavioral.py
    exists to catch. Taking equal slices of power instead keeps
    ``fade_out² + fade_in² == 1`` while still moving in identical, beat-locked
    increments::

        fade_out[k] = sqrt(1 - k/(N-1))     fade_in[k] = sqrt(k/(N-1))

    Dividing by ``N-1`` rather than ``N`` is what makes the last plateau land on
    exactly (0.0, 1.0). Dividing by ``N`` would leave A at sqrt(1/64) ≈ 0.125 when
    the window ends, breaking the exact handoff `_seam_blend()` assumes when it
    splices this window back into the surrounding mix.

    Parameters
    ----------
    trans_samples : int
        Length of the transition window in samples.
    steps : int
        Number of plateaus, normally ``plan.transition_bars * 4`` (one per beat
        in 4/4). Values below 2 fall back to a plain linear-in-power ramp,
        since a staircase needs at least a start and an end level.
    """
    n = trans_samples
    if n <= 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty.copy()

    steps = max(int(steps), 1)
    if steps < 2 or steps > n:
        # Degenerate: fewer than two plateaus, or more plateaus than samples.
        # Fall back to the continuous equal-power ramp these would quantize to.
        t = np.linspace(0.0, 1.0, n, dtype=np.float32)
        return np.sqrt(1.0 - t).astype(np.float32), np.sqrt(t).astype(np.float32)

    k = np.arange(steps, dtype=np.float64) / (steps - 1)   # 0.0 … 1.0 inclusive
    level_out = np.sqrt(1.0 - k)
    level_in = np.sqrt(k)

    # Equal plateaus; the remainder from integer division goes on the last one so
    # the returned arrays are exactly trans_samples long.
    base = n // steps
    widths = np.full(steps, base, dtype=int)
    widths[-1] += n - base * steps

    fade_out = np.repeat(level_out, widths).astype(np.float32)
    fade_in = np.repeat(level_in, widths).astype(np.float32)
    return fade_out, fade_in


def _stem_crossfade_curves(
    trans_samples: int,
    similarity: float,
    steps: "Optional[int]" = None,
) -> tuple:
    """
    Compute (fade_out_a, fade_in_b) envelope arrays for a single stem pair
    based on their similarity score.

    High similarity  (> 0.75): long blend — both stems are audible for most
                                of the transition ("extend the loop" feel)
    Medium (0.40-0.75):        standard equal-power (constant-power) crossfade
    Low    (< 0.40):           quick handoff — A exits fast, B enters late
                                to create contrast rather than mud

    When ``steps`` is given (the "stepped" transition effect), the similarity
    bands are bypassed entirely and a beat-quantized staircase is returned
    instead — see :func:`_stepped_crossfade_curves`. ``steps=None`` is the
    default and leaves every existing caller on the curves above, unchanged.

    Both envelopes are float32 numpy arrays of length ``trans_samples``.
    """
    if steps is not None:
        return _stepped_crossfade_curves(trans_samples, steps)

    n = trans_samples
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)

    if similarity >= 0.75:
        # Extended blend: A holds full until 40%, fades out by 90%
        #                 B fades in from 10%, full by 60%
        fade_out_a = np.where(t < 0.40, 1.0,
                     np.where(t < 0.90, 1.0 - (t - 0.40) / 0.50, 0.0)
                     ).astype(np.float32)
        fade_in_b  = np.where(t < 0.10, 0.0,
                     np.where(t < 0.60, (t - 0.10) / 0.50, 1.0)
                     ).astype(np.float32)

    elif similarity >= 0.40:
        # Standard EQUAL-POWER crossfade: cos/sin quarter-cycle, so
        # fade_out² + fade_in² = 1 at every sample. The previous curves
        # (raised-cosine, summing to 1.0 in *amplitude*) are equal-gain —
        # correct for correlated signals, but two different songs are
        # uncorrelated, so their powers add and the mix dipped ~3 dB at the
        # midpoint of every standard transition. Constant-power is what
        # DJ mixers and streaming automix crossfades use for exactly this
        # reason.
        fade_out_a = np.cos(0.5 * np.pi * t).astype(np.float32)
        fade_in_b  = np.sin(0.5 * np.pi * t).astype(np.float32)

    else:
        # Sharp handoff: A exits by 50%, B enters after 50%
        fade_out_a = np.where(t < 0.50, 1.0 - t / 0.50, 0.0).astype(np.float32)
        fade_in_b  = np.where(t < 0.50, 0.0, (t - 0.50) / 0.50).astype(np.float32)

    return fade_out_a, fade_in_b


# ---------------------------------------------------------------------------
# Transition renderer
# ---------------------------------------------------------------------------

class DJEngine:
    """
    Renders a planned DJ transition between two audio clips.

    The engine applies:
      1. Tempo matching (time-stretch Song B to match Song A's BPM)
      2. An exit effect on Song A (echo, filter sweep or reverb)
      3. Bass swap at the midpoint (A's bass is cut as B comes in)
      4. Volume crossfade over the second half (A fades out, B fades in)

    Both clips should be mono numpy arrays at the same sample rate.
    """

    def __init__(self, sr: int = 44100) -> None:
        self.sr = sr

    def _apply_dynamic_eq_fade(
        self,
        audio: np.ndarray,
        fade_samples: int,
        direction: str = "out",
    ) -> np.ndarray:
        """
        Frequency-selective fade that mimics professional DJ EQ sweeps.

        Instead of a flat volume fade across all frequencies, this:
        - Fades highs FIRST (brightness disappears early)
        - Fades mids at normal rate
        - Fades bass LAST (energy stays grounded longer)

        For "in" direction, bass enters first, highs bloom in (natural entry)
        This prevents the harsh bass clash that makes amateur mixes sound bad.
        """
        try:
            import scipy.signal as sig
        except ImportError:
            # Degrade gracefully when scipy is absent — simple cosine/sine envelope
            tail_start = max(0, len(audio) - fade_samples)
            if direction == "out":
                t = np.linspace(0.0, np.pi / 2.0, len(audio), dtype=np.float32)
                return (audio * np.cos(t)).astype(np.float32)
            else:
                # Head is silent; tail rises 0→1
                result = np.zeros(len(audio), dtype=np.float32)
                seg_len = len(audio) - tail_start
                t = np.linspace(0.0, np.pi / 2.0, seg_len, dtype=np.float32)
                result[tail_start:] = audio[tail_start:] * np.sin(t)
                return result

        if len(audio) < fade_samples or fade_samples < 256:
            # Too short for frequency splitting — fall back to simple envelope
            tail_start = max(0, len(audio) - fade_samples)
            if direction == "out":
                t = np.linspace(0.0, np.pi / 2.0, len(audio), dtype=np.float32)
                return (audio * np.cos(t)).astype(np.float32)
            else:
                result = np.zeros(len(audio), dtype=np.float32)
                seg_len = len(audio) - tail_start
                t = np.linspace(0.0, np.pi / 2.0, seg_len, dtype=np.float32)
                result[tail_start:] = audio[tail_start:] * np.sin(t)
                return result.astype(np.float32)

        # Design 3-band crossover filters
        nyq = self.sr / 2.0
        low_cut = min(150.0 / nyq, 0.95)    # Below 150 Hz = bass/sub
        mid_cut = min(2500.0 / nyq, 0.95)   # 150-2500 Hz = mids/vocals

        # Low-pass for bass
        sos_low = sig.butter(4, low_cut, btype='low', output='sos')
        # Band-pass for mids
        sos_mid = sig.butter(4, [low_cut, mid_cut], btype='band', output='sos')
        # High-pass for highs
        sos_high = sig.butter(4, mid_cut, btype='high', output='sos')

        # Split audio into 3 frequency bands
        low  = sig.sosfilt(sos_low, audio).astype(np.float32)
        mid  = sig.sosfilt(sos_mid, audio).astype(np.float32)
        high = sig.sosfilt(sos_high, audio).astype(np.float32)

        # Build per-band fades with different speeds. Every one runs the whole
        # way, 1 to 0 or 0 to 1, so nothing jumps where the window ends.
        t = np.linspace(0.0, np.pi / 2.0, fade_samples, dtype=np.float32)
        fast = np.clip(t * 1.4, 0, np.pi / 2)
        slow = np.pi / 2 * np.linspace(0.0, 1.0, fade_samples, dtype=np.float32) ** 1.6

        if direction == "out":
            # Exiting: highs vanish first, bass lingers
            fade_high, fade_mid, fade_low = np.cos(fast), np.cos(t), np.cos(slow)
        else:
            # Entering: bass arrives first, highs bloom last
            fade_high, fade_mid, fade_low = np.sin(slow), np.sin(t), np.sin(fast)

        # Apply per-band envelopes to the tail (last fade_samples).
        # out: head plays at full amplitude, tail fades 1→0 (song A exits)
        # in:  head is completely silent, tail rises 0→1 (song B enters)
        tail_start = len(audio) - fade_samples
        tail = (low[tail_start:]  * fade_low
                + mid[tail_start:]  * fade_mid
                + high[tail_start:] * fade_high)

        # The three bands do not add back up to the exact original (the filters
        # turn its phase), so blend into the untouched song over 30 ms on the
        # side where it carries on at full level.
        seam = min(int(0.030 * self.sr), fade_samples // 8)
        if direction == "out":
            tail[:seam] = _seam_blend(audio[tail_start : tail_start + seam], tail[:seam])
            result = np.copy(audio)
        else:
            tail[-seam:] = _seam_blend(tail[-seam:], audio[-seam:])
            # Zero the head — Song B is completely silent before the 0 mark.
            result = np.zeros_like(audio)
        result[tail_start:] = tail
        return result

    def _transition_window(
        self,
        a_trans: np.ndarray,
        b_trans: np.ndarray,
        plan: TransitionPlan,
        bpm: float,
        transition_effect: str,
        bridge_beat: Optional[np.ndarray],
        bridge_gain: float,
    ) -> np.ndarray:
        """
        The overlap of A and B, both already cut to the window and running at
        `bpm`. render() and render_chain() share it.
        """
        sr = self.sr
        n = len(a_trans)

        # --- Exit effect on Song A ---
        # "stepped" names a crossfade curve, not an exit effect, and this path
        # has no stems to step. Treat it as "auto" so a stem-less song keeps the
        # exit treatment it gets today instead of silently losing it.
        effect = transition_effect
        if effect in ("auto", "stepped"):
            # clashing keys → close with a low pass sweep; else, or unknown → echo throw
            effect = "filter" if 0.0 <= plan.harmonic_score < _CLASH_SCORE else "echo"
        a_trans = _apply_exit_effect(a_trans, sr, bpm, effect)

        # --- Bass swap: A loses its bass from the swap bar on ---
        swap = min(int(plan.eq.bass_swap_bar * (n / max(plan.transition_bars, 1))), n)
        hp_b, hp_a = _butter_highpass(plan.eq.bass_crossover_hz, sr)
        a_trans = np.concatenate([a_trans[:swap], _apply_filter(a_trans[swap:], hp_b, hp_a)])

        # --- Sequential handoff crossfade ---
        #
        #   Song A  |══FULL══|══FADE OUT══|
        #   Song B  |░░░░░░░░|══RISE IN═══|
        #                    ^
        #                 0 mark / B enters
        #
        # First half: Song A alone, Song B silent. Second half: A falls and B
        # rises per frequency band. The two never play at full level together.
        tail = n - n // 2
        mixed = (self._apply_dynamic_eq_fade(a_trans, tail, direction="out")
                 + self._apply_dynamic_eq_fade(b_trans, tail, direction="in"))

        # --- Bridge beat layer (optional) ---
        # A full sine arch: it rises from 0, peaks at the midpoint, and falls
        # back to 0, so the mix gets a "DJ drops a loop" feel.
        if bridge_beat is not None and len(bridge_beat) > 0:
            beat = np.tile(bridge_beat, n // len(bridge_beat) + 1)[:n]
            mixed = mixed + beat * np.sin(np.linspace(0.0, np.pi, n, dtype=np.float32)) * bridge_gain
        return mixed

    # ------------------------------------------------------------------
    # Main render
    # ------------------------------------------------------------------

    def render(
        self,
        track_a: np.ndarray,
        track_b: np.ndarray,
        plan: TransitionPlan,
        full_output: bool = True,
        bridge_beat: Optional[np.ndarray] = None,
        bridge_gain: float = 0.38,
        transition_effect: str = "auto",
    ) -> np.ndarray:
        """
        Render the full DJ mix of track_a into track_b.

        Parameters
        ----------
        track_a : np.ndarray
            Outgoing track (mono float32).
        track_b : np.ndarray
            Incoming track (mono float32).
        plan : TransitionPlan
            Output of plan_transition().
        full_output : bool
            If True, include pre-transition content from A and post-transition
            content from B to produce a full continuous mix.
        bridge_beat : np.ndarray, optional
            A drum/beat loop (mono float32) to layer over the transition.
            Tiled to fill the window; shaped with a sin-arch envelope so it
            rises from silence at the start, peaks at the midpoint, and falls
            back to silence at the end.  Produces a "DJ drops a loop" feel.
        transition_effect : str
            Smart effect applied to Song A's transition window to signal the
            exit.  Options:
              "none"        — no extra processing
              "echo"        — beat-sync echo throw
              "filter"      — low-pass filter sweep (closes over the window)
              "reverb"      — diffuse reverb tail
              "auto"        — choose based on harmonic_score and plan length
                             (echo for matched keys, filter for clashes)
        bridge_gain : float
            Peak gain of the bridge beat layer (default 0.38 ≈ −8 dBFS
            below peaks of A and B, so it supports but doesn't overpower).

        Returns
        -------
        np.ndarray — mixed audio (mono float32).
        """
        # --- Input validation ---
        if len(track_a) == 0 or len(track_b) == 0:
            raise ValueError("Both tracks must have non-zero length")

        if plan.transition_seconds <= 0 or plan.transition_seconds > 300:
            raise ValueError(
                f"Transition must be 0 < seconds ≤ 300; got {plan.transition_seconds}"
            )

        if plan.bpm_a <= 0 or plan.bpm_b <= 0:
            raise ValueError(f"BPM must be > 0; got A={plan.bpm_a}, B={plan.bpm_b}")

        if not np.isfinite(track_a).all():
            raise ValueError("Track A contains NaN or Inf values")
        if not np.isfinite(track_b).all():
            raise ValueError("Track B contains NaN or Inf values")

        if bridge_beat is not None:
            if len(bridge_beat) == 0:
                bridge_beat = None
            elif not np.isfinite(bridge_beat).all():
                raise ValueError("Bridge beat contains NaN or Inf values")

        if not (0.0 <= bridge_gain <= 1.0):
            log.warning("bridge_gain %.2f out of [0, 1] — clamping", bridge_gain)
            bridge_gain = max(0.0, min(1.0, bridge_gain))

        sr = self.sr

        # --- Tempo match: time-stretch B to A's BPM ---
        stretch_ratio = plan.tempo_shift_ratio
        log.info("Tempo matching: stretching B by %.3f×", stretch_ratio)
        track_b_stretched = _time_stretch(track_b, stretch_ratio)

        # --- Compute transition sample boundaries ---
        exit_sample_a = int(plan.exit_time_a * sr)
        trans_samples = int(plan.transition_seconds * sr)

        # --- Beat-grid lock ---
        #
        # exit_time_a and entry_time_b are both bar starts (plan_transition snaps
        # them to the detected bars), and stretched B runs at A's tempo. Starting
        # B's window exactly on its own bar start therefore puts every bar of B
        # on a bar of A. Never compare the two cues modulo a bar counted from
        # sample 0: each file has its own lead in, so that says nothing about
        # where the bars are.
        #
        # b_start indexes *stretched* B: time_stretch(rate=r) maps t to t/r.
        bar_samples    = sr * 60.0 / plan.bpm_a * 4
        b_start = _clamp_entry_sample(
            int(round(plan.entry_time_b * sr / _effective_ratio(plan.tempo_shift_ratio))),
            len(track_b_stretched), trans_samples, sr, bar_samples, "render")
        exit_sample_a  = max(0, min(exit_sample_a,  len(track_a) - 1))

        # --- Extract the overlapping windows ---
        a_trans = track_a[exit_sample_a : exit_sample_a + trans_samples]
        b_trans = track_b_stretched[b_start : b_start + trans_samples]

        # Pad if shorter than expected
        a_trans = _pad_or_trim(a_trans, trans_samples)
        b_trans = _pad_or_trim(b_trans, trans_samples)

        mixed_transition = self._transition_window(
            a_trans, b_trans, plan, plan.bpm_a, transition_effect, bridge_beat, bridge_gain)

        # --- Assemble full output ---
        if full_output:
            pre_a    = track_a[:exit_sample_a]
            post_b   = track_b_stretched[b_start + trans_samples:]
            result   = np.concatenate([pre_a, mixed_transition, post_b])
        else:
            result = mixed_transition

        # --- Peak normalise to -1 dBFS (headroom without distortion) ---
        # Prefer this over tanh soft-limiting which bends the waveform shape.
        peak = float(np.abs(result).max())
        if peak > 0.0:
            result = result / peak * 0.891  # 0.891 ≈ -1 dBFS

        return result.astype(np.float32)

    # ------------------------------------------------------------------
    # Multi-song chain render
    # ------------------------------------------------------------------

    def render_chain(
        self,
        tracks: list,
        plans: list,
        bridge_beats: Optional[list] = None,
        bridge_gain: float = 0.38,
        transition_effect: str = "auto",
        stems_dirs: Optional[list] = None,
    ) -> np.ndarray:
        """
        Render a continuous N-song DJ mix chain.

        All songs are pre-warped to Song 1's BPM for temporal consistency,
        then stitched:

          [pre_A] → [trans AB] → [mid_B] → [trans BC] → [mid_C] → … → [post_N]

        Parameters
        ----------
        tracks : list of N mono float32 arrays (same sr as self.sr)
        plans  : list of N-1 TransitionPlan objects
                 plans[i] describes the transition from tracks[i] → tracks[i+1]
        bridge_beats : list of N-1 optional beat arrays (or None to skip beats)
        bridge_gain  : peak gain of each bridge beat layer
        stems_dirs   : optional list of N Path-like objects (one per track).
                       When both stems_dirs[i] and stems_dirs[i+1] are non-None
                       and the directories exist, the transition window for pair
                       (i, i+1) is rendered via render_stem_blend() which applies
                       per-stem LUFS normalization and the bass-swap envelope
                       (Gaps 1A and 1B).

                       Note: render_stem_blend() operates on the *original* (un-
                       pre-stretched) tracks so it can time-stretch stems to match
                       plan.tempo_shift_ratio.  For N>2 chains where bpm_a ≠ bpm_1
                       the resulting transition window is resampled to fit the
                       chain's pre-stretched timeline — a minor quality trade-off
                       that is inaudible over a short (8–32 bar) transition.

        Returns
        -------
        np.ndarray — mono float32 mix at self.sr
        """
        sr = self.sr
        n = len(tracks)
        if n < 2:
            raise ValueError("render_chain needs at least 2 tracks")
        if len(plans) != n - 1:
            raise ValueError(f"Expected {n-1} plans for {n} tracks, got {len(plans)}")

        for i, track in enumerate(tracks):
            if len(track) == 0:
                raise ValueError(f"Empty audio for track {i + 1}")

        if bridge_beats is None:
            bridge_beats = [None] * (n - 1)

        # ── Pre-stretch: warp all songs to Song 1's BPM ──────────────────
        # tracks[0] is the reference; tracks[i>0] are stretched with
        # time-stretch rate = bpm_song1 / original_bpm_i (rate > 1 shortens).
        bpm1 = _safe_bpm(plans[0].bpm_a)
        stretch_ratios: list = [1.0]
        stretched: list = [tracks[0]]
        for i in range(1, n):
            orig_bpm = plans[i - 1].bpm_b
            ratio    = _safe_ratio(bpm1 / _safe_bpm(orig_bpm))
            stretch_ratios.append(ratio)
            stretched.append(_time_stretch(tracks[i], ratio))
            log.info(
                "Chain: stretched song %d (%.1f BPM → %.1f BPM, ratio=%.3f)",
                i + 1, orig_bpm, bpm1, ratio,
            )

        def _orig_to_stretched(t_sec: float, idx: int) -> int:
            """Convert an original-time second offset to a sample index in stretched[idx]."""
            # time_stretch(rate=r) maps t_orig → t_stretched = t_orig / r
            # r is always ≥ _MIN_STRETCH (0.5) after _safe_ratio — no max guard needed
            return int(round(t_sec * sr / _effective_ratio(stretch_ratios[idx])))

        # Transition length in samples (always relative to bpm1 after pre-stretch)
        def _trans_samples(plan: "TransitionPlan") -> int:
            return int(plan.transition_bars * 4 * (60.0 / bpm1) * sr)

        # Bar length shared by every song (all audio is now at bpm1)
        bar_samples = sr * 60.0 / bpm1 * 4

        # ── Build chain segments ─────────────────────────────────────────
        segments: list = []
        next_exit = _orig_to_stretched(plans[0].exit_time_a, 0)   # where the song now playing leaves

        for i, plan in enumerate(plans):
            audio_a = stretched[i]
            audio_b = stretched[i + 1]

            exit_sample_a  = max(0, min(next_exit, len(audio_a) - 1))
            trans_s        = _trans_samples(plan)
            # Both cues are bar starts, so B enters on its own bar start and the
            # bars line up (see the beat-grid lock note in render()).
            b_start        = _clamp_entry_sample(
                _orig_to_stretched(plan.entry_time_b, i + 1),
                len(audio_b), trans_s, sr, bar_samples, f"chain[{i}]")

            if i < len(plans) - 1:
                next_exit = _orig_to_stretched(plans[i + 1].exit_time_a, i + 1)
                if next_exit < b_start + trans_s:
                    # The two plans were made apart: B would leave before it has fully
                    # come in, and play a stretch twice. Leave room for both overlaps,
                    # then move the exit forward by whole bars (1 percent of a bar is
                    # jitter of the beat grid) to where the entry overlap ends or later.
                    b_start = _clamp_entry_sample(
                        b_start, len(audio_b), trans_s + _trans_samples(plans[i + 1]),
                        sr, bar_samples, f"chain[{i}], both overlaps")
                    bars_on = max(0, math.ceil((b_start + trans_s - next_exit) / bar_samples - 0.01))
                    next_exit = max(b_start + trans_s, next_exit + int(round(bars_on * bar_samples)))

            # Extract windows
            a_trans = _pad_or_trim(audio_a[exit_sample_a : exit_sample_a + trans_s], trans_s)
            b_trans = _pad_or_trim(audio_b[b_start : b_start + trans_s], trans_s)

            # ── Transition: stem-blend (Gap 1C) or sequential crossfade ────
            _use_stems = (
                stems_dirs is not None
                and stems_dirs[i] is not None
                and stems_dirs[i + 1] is not None
                and Path(stems_dirs[i]).is_dir()
                and Path(stems_dirs[i + 1]).is_dir()
            )
            if _use_stems:
                # render_stem_blend operates on the original tracks so it can
                # time-stretch stems via plan.tempo_shift_ratio.
                _blend = self.render_stem_blend(
                    tracks[i], tracks[i + 1], plan,
                    stems_dir_a=stems_dirs[i],
                    stems_dir_b=stems_dirs[i + 1],
                    full_output=False,
                    bridge_beat=bridge_beats[i],
                    bridge_gain=bridge_gain,
                )
                # Fit to chain's pre-stretched transition window length.
                # For 2-song chains and same-BPM songs this is a no-op.
                if len(_blend) != trans_s:
                    ratio_fit = len(_blend) / max(trans_s, 1)
                    _blend = _time_stretch(_blend, ratio_fit)
                mixed = _pad_or_trim(_blend, trans_s).astype(np.float32)
                log.info(
                    "Chain [%d→%d]: stem-blend transition (Gap 1C, %d samples)",
                    i + 1, i + 2, trans_s,
                )
            else:
                # The echo runs at the chain's tempo, not at A's own
                mixed = self._transition_window(
                    a_trans, b_trans, plan, bpm1, transition_effect, bridge_beats[i], bridge_gain)

            # ── Pre-segment (first song only) ──────────────────────────
            if i == 0:
                segments.append(audio_a[:exit_sample_a])

            segments.append(mixed)

            # ── Post-transition body ────────────────────────────────────
            if i < len(plans) - 1:
                # Middle song: B's body runs from after its entry transition
                # to where it needs to exit for the NEXT transition.
                segments.append(audio_b[b_start + trans_s : next_exit])
            else:
                # Last song: take everything after the entry transition
                tail_b = audio_b[b_start + trans_s :]
                if len(tail_b) > 0:
                    segments.append(tail_b)

        # ── Concatenate and peak-normalise ───────────────────────────────
        result = np.concatenate([s for s in segments if len(s) > 0])
        peak   = float(np.abs(result).max())
        if peak > 0.0:
            result = result / peak * 0.891  # −1 dBFS headroom

        log.info(
            "Chain render complete: %d songs, %.1f s total",
            n, len(result) / sr,
        )
        return result.astype(np.float32)

    # ------------------------------------------------------------------
    # Stem-aware intelligent mixing
    # ------------------------------------------------------------------

    def render_stem_blend(
        self,
        track_a: np.ndarray,
        track_b: np.ndarray,
        plan: "TransitionPlan",
        stems_dir_a: "Optional[Path]" = None,
        stems_dir_b: "Optional[Path]" = None,
        full_output: bool = True,
        bridge_beat: "Optional[np.ndarray]" = None,
        bridge_gain: float = 0.38,
        transition_effect: str = "auto",
    ) -> np.ndarray:
        """
        Render a DJ mix with per-stem intelligent blending.

        When stems are available for both songs, each stem pair (vocals,
        drums, bass, other) is mixed independently with a crossfade curve
        tuned to their acoustic similarity:

          High similarity  → extended blend + loop extension:
                             A's stem keeps playing (looped from its last
                             2 bars) while B's stem fades in gradually.
                             Gives the "instruments continue naturally"  feel.

          Medium similarity → standard cosine crossfade.

          Low similarity   → sharp handoff: A exits first, B enters after.
                             Maximises contrast between the two sounds.

        Falls back to the standard ``render()`` method if stems are missing.

        An "echo", "filter" or "reverb" asked for by name is put on A's vocals,
        drums and other before their fade; the bass swap stays clean. "auto"
        adds no effect here, unlike in render().

        Parameters
        ----------
        stems_dir_a / stems_dir_b : Path, optional
            Directory containing vocals.flac/wav, drums.flac/wav,
            bass.flac/wav, other.flac/wav for each song.
        """
        sr = self.sr

        # ── Try to load stems ──────────────────────────────────────────────
        stems_a: Dict[str, Optional[np.ndarray]] = {}
        stems_b: Dict[str, Optional[np.ndarray]] = {}

        if stems_dir_a and stems_dir_b:
            for s in _STEM_NAMES:
                stems_a[s] = _load_stem(stems_dir_a, s, sr)
                stems_b[s] = _load_stem(stems_dir_b, s, sr)

        have_stems = any(v is not None for v in stems_a.values()) and \
                     any(v is not None for v in stems_b.values())
        self.used_stems = have_stems   # the remix task reports the path taken

        # ── Fallback: no stems available ──────────────────────────────────
        if not have_stems:
            log.info("render_stem_blend: no stems found — falling back to render()")
            return self.render(
                track_a, track_b, plan,
                full_output=full_output,
                bridge_beat=bridge_beat,
                bridge_gain=bridge_gain,
                transition_effect=transition_effect,
            )

        # ── Tempo match track_b and pitch shift it to align keys (Gap 1B) ──
        stretch_ratio = plan.tempo_shift_ratio
        ps = plan.suggested_pitch_shift   # bounded by remix.max_pitch_shift_semitones
        if ps != 0.0:
            log.info("Applying pitch shift of %+.1f semitones to Song B", ps)
        track_b_stretched = _time_stretch(track_b, stretch_ratio, ps)

        # Same ratio and shift for each stem of B
        stretched_b: Dict[str, Optional[np.ndarray]] = {
            s: _time_stretch(stem, stretch_ratio, ps) if stem is not None else None
            for s, stem in stems_b.items()
        }

        # ── Per-stem LUFS normalization (FxNorm-Automix scheme) ───────────
        #
        # Each stem type is normalized to its corpus-derived LUFS target
        # (drums → ~-18.5, bass → ~-21.0, vocals → ~-19.5, other → ~-21.5).
        # Using per-stem-type targets (not one flat -20 LUFS) preserves the
        # natural loudness relationships between stem types while preventing
        # inter-stem collisions when summing.  Falls back to -20 LUFS flat if
        # no corpus cache exists (data/stem_lufs_targets.json).
        #
        # Reference: Steinmetz et al. ISMIR 2022 (FxNorm-Automix).
        _corpus_targets = load_stem_targets()

        stems_a_input = {
            s: (stems_a[s], sr)
            for s in _STEM_NAMES if stems_a.get(s) is not None
        }
        stems_b_input = {
            s: (stretched_b[s], sr)
            for s in _STEM_NAMES if stretched_b.get(s) is not None
        }

        if stems_a_input:
            normed_a = normalize_stems_to_corpus_targets(stems_a_input, targets=_corpus_targets)
            for s in normed_a:
                stems_a[s] = normed_a[s]
            log.info("FxNorm corpus-targets applied to Song A stems")

        if stems_b_input:
            normed_b = normalize_stems_to_corpus_targets(stems_b_input, targets=_corpus_targets)
            for s in normed_b:
                stretched_b[s] = normed_b[s]
            log.info("FxNorm corpus-targets applied to Song B stems")

        # ── Compute transition boundaries ─────────────────────────────────
        exit_sample_a = int(plan.exit_time_a * sr)
        trans_samples = int(plan.transition_seconds * sr)

        # "stepped": quantize the stem crossfade to one equal-power step per
        # beat instead of a continuous sweep. transition_seconds is itself
        # derived as transition_bars * 4 * (60/bpm_a) in dj_analysis, so
        # transition_bars * 4 equal slices of trans_samples land exactly on the
        # beat grid — no drift against the sample-level lock. None everywhere
        # else, which leaves the similarity curves untouched.
        stepped = str(transition_effect).lower() == "stepped"
        fade_steps = (plan.transition_bars * 4) if stepped else None
        if stepped:
            log.info(
                "Stepped crossfade: %d beats over %d bars (%.2fs), "
                "equal-power increments of 1/%d",
                fade_steps, plan.transition_bars, plan.transition_seconds,
                max(fade_steps - 1, 1),
            )
        # Both cues are bar starts, so B enters on its own bar start and the bars
        # line up (see the beat-grid lock note in render()).
        entry_sample_b = _clamp_entry_sample(
            int(round(plan.entry_time_b * sr / _effective_ratio(plan.tempo_shift_ratio))),
            len(track_b_stretched), trans_samples, sr,
            sr * 60.0 / plan.bpm_a * 4, "render_stems")
        exit_sample_a  = max(0, min(exit_sample_a,  len(track_a) - 1))

        # Normalised stems add up to a different level than the song they came
        # from, and that song plays untouched on the other side of each seam.
        # Bring both sums to their own song's level over the two bars at the seam.
        edge = min(int(sr * 60.0 / plan.bpm_a * 8), trans_samples)
        _match_stem_level(stems_a, track_a, exit_sample_a, edge)
        _match_stem_level(stretched_b, track_b_stretched, entry_sample_b + trans_samples - edge, edge)

        # ── Masking-aware multiband EQ (Hafezi & Reiss 2015 offline variant) ─
        #
        # Runs BEFORE the crossfade envelope / _stem_bass_ramp() below, on the
        # vocals/drums/other stem pairs only — never bass. protect_bands=[0]
        # additionally guarantees this never touches the sub/bass range even
        # within those non-bass stems (e.g. kick fundamental bleeding into the
        # drums stem), so _stem_bass_ramp() and the existing dynamic low-shelf
        # remain the sole authority over low end, unchanged.
        #
        # Reduces mid/high-band masking BIDIRECTIONALLY (each stem can duck
        # the other where it wastes a band the other needs — see
        # unmask_stem_pair()'s docstring for why a single fixed masker/maskee
        # assignment doesn't fit a crossfade, where dominance flips over time).
        #
        # Best-effort: any failure here falls back to the unprocessed stems
        # rather than aborting the whole render — this is an additive
        # refinement on top of the proven bass-clash fix, not a dependency of it.
        if unmask_stem_pair is not None and _MASKING_EQ_ENABLED:
            _masked_stems: List[str] = []
            for _s in ("vocals", "drums", "other"):
                _a_full = stems_a.get(_s)
                _b_full = stretched_b.get(_s)
                if _a_full is None or _b_full is None:
                    continue

                _a_start, _a_end = exit_sample_a, min(exit_sample_a + trans_samples, len(_a_full))
                _b_start, _b_end = entry_sample_b, min(entry_sample_b + trans_samples, len(_b_full))
                if _a_end <= _a_start or _b_end <= _b_start:
                    continue

                _a_window = _pad_or_trim(_a_full[_a_start:_a_end], trans_samples)
                _b_window = _pad_or_trim(_b_full[_b_start:_b_end], trans_samples)

                try:
                    _proc_a, _proc_b = unmask_stem_pair(
                        _a_window, _b_window, sr,
                        strength=_MASKING_EQ_STRENGTH,
                        max_atten_db=_MASKING_EQ_MAX_ATTEN_DB,
                        protect_bands=[0],
                    )
                except Exception as exc:
                    log.warning(
                        "Masking-aware EQ failed for stem '%s' (non-critical, "
                        "using unprocessed stem): %s", _s, exc,
                    )
                    continue

                # Write the processed window back into a COPY of the full stem
                # — only within the original array's bounds, so audio outside
                # the transition window is never touched.
                _a_write_len = _a_end - _a_start
                if _a_write_len > 0 and _proc_a is not None:
                    _a_full = _a_full.copy()
                    _a_full[_a_start:_a_end] = _proc_a[:_a_write_len]
                    stems_a[_s] = _a_full

                _b_write_len = _b_end - _b_start
                if _b_write_len > 0 and _proc_b is not None:
                    _b_full = _b_full.copy()
                    _b_full[_b_start:_b_end] = _proc_b[:_b_write_len]
                    stretched_b[_s] = _b_full

                _masked_stems.append(_s)

            if _masked_stems:
                log.info(
                    "Masking-aware EQ applied (strength=%.1f, max_atten=%.1f dB): %s",
                    _MASKING_EQ_STRENGTH, _MASKING_EQ_MAX_ATTEN_DB,
                    ", ".join(_masked_stems),
                )

        # ── Per-stem similarity + crossfade curves ─────────────────────────
        similarities: Dict[str, float] = {}
        for s in _STEM_NAMES:
            similarities[s] = _stem_similarity(stems_a.get(s), stems_b.get(s), sr)
            log.info("Stem similarity  %-8s  %.2f  → %s",
                     s, similarities[s],
                     "extended blend" if similarities[s] >= 0.75 else
                     "crossfade" if similarities[s] >= 0.40 else "sharp handoff")

        # ── Build stem-blended transition window ──────────────────────────
        transition_mix = np.zeros(trans_samples, dtype=np.float32)

        for s in _STEM_NAMES:
            effect = transition_effect if s != "bass" else "none"
            stem_a_full = stems_a.get(s)
            stem_b_full = stretched_b.get(s)
            sim = similarities[s]

            # ── Bass stem: true stem-level bass muting (Stage 2C) ────────
            #
            # Song A's bass tapers to zero before the swap point via a cosine
            # taper (_stem_bass_ramp). Song B enters clean at the swap.
            # This is a direct sample-domain operation on the Demucs bass
            # stem — no IIR approximation, no bleed between tracks.
            #
            # A 100 ms cosine ramp avoids the click that a hard instantaneous
            # cut would produce on sustained bass notes.
            if s == "bass":
                swap_sample = int(
                    plan.eq.bass_swap_bar
                    * (trans_samples / max(plan.transition_bars, 1))
                )
                swap_sample = max(1, min(swap_sample, trans_samples - 1))

                # 100 ms cosine ramp (clamped to available headroom)
                ramp_samples = min(int(0.10 * sr), swap_sample, trans_samples - swap_sample)

                # Resolve the actual stem slices here so _stem_bass_ramp gets them
                a_raw = stem_a_full
                b_raw = stem_b_full

                if a_raw is not None and b_raw is not None:
                    a_slice_bass = _pad_or_trim(
                        a_raw[exit_sample_a : exit_sample_a + trans_samples], trans_samples
                    )
                    b_slice_bass = _pad_or_trim(
                        b_raw[entry_sample_b : entry_sample_b + trans_samples], trans_samples
                    )
                    ducked_a, ducked_b = _stem_bass_ramp(
                        a_slice_bass, b_slice_bass, swap_sample, ramp_samples
                    )
                    transition_mix += ducked_a + ducked_b
                    log.info(
                        "Bass swap (cosine ramp): A exits over %d ms at sample %d, "
                        "B enters clean",
                        int(ramp_samples / sr * 1000), swap_sample,
                    )
                    continue   # Skip the generic stem A/B slice code below

                # If one stem is missing, fall back to generic crossfade
                fade_out, fade_in = _stem_crossfade_curves(trans_samples, sim, fade_steps)
            else:
                fade_out, fade_in = _stem_crossfade_curves(trans_samples, sim, fade_steps)

            # ── Stem A segment: exit window ───────────────────────────────
            if stem_a_full is not None:
                a_start = exit_sample_a
                a_end   = min(a_start + trans_samples, len(stem_a_full))
                a_slice = stem_a_full[a_start:a_end]

                # Loop extension is skipped under "stepped": the staircase is
                # meant to step Song A's own outgoing audio down, and tiling its
                # last 2 bars would apply it to a synthetic loop instead.
                if sim >= 0.75 and not stepped:
                    # Loop extension: extract last 2 bars, tile to fill window
                    loop = _extract_rhythmic_loop(stem_a_full[:exit_sample_a],
                                                  plan.bpm_a, sr, bars=2)
                    # Tile the loop to fill trans_samples
                    reps  = int(np.ceil(trans_samples / max(len(loop), 1)))
                    tiled = np.tile(loop, reps)[:trans_samples]
                    a_contrib = _apply_exit_effect(tiled, sr, plan.bpm_a, effect) * fade_out
                elif len(a_slice) > 0:
                    padded    = _pad_or_trim(a_slice, trans_samples)
                    a_contrib = _apply_exit_effect(padded, sr, plan.bpm_a, effect) * fade_out
                else:
                    a_contrib = np.zeros(trans_samples, dtype=np.float32)

                transition_mix += a_contrib

            # ── Stem B segment: entry window ──────────────────────────────
            if stem_b_full is not None:
                b_start = entry_sample_b
                b_end   = min(b_start + trans_samples, len(stem_b_full))
                b_slice = stem_b_full[b_start:b_end]
                if len(b_slice) > 0:
                    padded    = _pad_or_trim(b_slice, trans_samples)
                    b_contrib = padded * fade_in
                    transition_mix += b_contrib

        # ── Bridge beat layer ─────────────────────────────────────────────
        if bridge_beat is not None and len(bridge_beat) > 0:
            reps = int(np.ceil(trans_samples / len(bridge_beat)))
            tiled_beat = np.tile(bridge_beat, reps)[:trans_samples]
            bell = np.sin(np.pi * np.linspace(0, 1, trans_samples, dtype=np.float32))
            transition_mix += tiled_beat * bell * bridge_gain

        # ── Normalise transition window (stem sum + bridge beat can clip) ──
        # Must run AFTER the bridge-beat layer: normalizing first let the
        # bridge beat push an already-normalized window back past 1.0. A full
        # mix is normalised as a whole below; scaling the window alone would
        # open a step at both seams.
        if not full_output:
            peak = float(np.abs(transition_mix).max())
            return transition_mix / peak if peak > 1.0 else transition_mix

        # ── Assemble full output ───────────────────────────────────────────

        # Pre-transition: Song A from start to exit point
        pre_a = track_a[:exit_sample_a] if len(track_a) > exit_sample_a else track_a

        # Post-transition: Song B from (entry + transition) onward
        post_b_start = entry_sample_b + trans_samples
        post_b = track_b_stretched[post_b_start:] if len(track_b_stretched) > post_b_start \
                 else np.zeros(0, dtype=np.float32)

        # ── Seam smoothing ─────────────────────────────────────────────────
        # The transition window is a Demucs stem sum, FxNorm-renormalized and
        # possibly peak-scaled — none of which exactly equals the original
        # full mixes it butts against (stems never sum bit-exactly to the
        # source, and the window-local gain isn't applied to pre_a/post_b).
        # A hard concatenate therefore steps in level/timbre at both seams.
        # Blend each seam over ~30 ms: original A → window at entry,
        # window → stretched B at exit.
        seam = min(int(0.030 * sr), trans_samples // 8)
        if seam > 1:
            a_cont = track_a[exit_sample_a : exit_sample_a + seam]
            if len(a_cont) == seam:
                transition_mix[:seam] = _seam_blend(a_cont, transition_mix[:seam])
            b_tail_start = entry_sample_b + trans_samples - seam
            if b_tail_start >= 0 and b_tail_start + seam <= len(track_b_stretched):
                transition_mix[-seam:] = _seam_blend(
                    transition_mix[-seam:],
                    track_b_stretched[b_tail_start : b_tail_start + seam],
                )

        mix = np.concatenate([pre_a, transition_mix, post_b]).astype(np.float32)

        # Final normalise to -1 dBFS, like render() and render_chain(). At 0 dBFS
        # the mastering report counted the peaks as clipping and failed the mix.
        peak = float(np.abs(mix).max())
        if peak > 0.891:
            mix *= 0.891 / peak

        log.info(
            "render_stem_blend complete: %.1f s  (pre=%.1fs trans=%.1fs post=%.1fs)  "
            "stems=[%s]",
            len(mix) / sr,
            len(pre_a) / sr,
            len(transition_mix) / sr,
            len(post_b) / sr,
            " ".join(f"{s}:{similarities[s]:.2f}" for s in _STEM_NAMES),
        )
        return mix


# ---------------------------------------------------------------------------
# DSP helpers (continued)
# ---------------------------------------------------------------------------

def _seam_blend(from_sig: np.ndarray, to_sig: np.ndarray) -> np.ndarray:
    """
    Linear (equal-gain) crossfade from ``from_sig`` to ``to_sig`` over their
    full (equal) length: 100% from_sig at sample 0, 100% to_sig at the last
    sample. Used to smooth the splice seams around the stem-blended
    transition window.

    Deliberately equal-GAIN, not equal-power like _stem_crossfade_curves:
    seam material is two renderings of the *same* moment of the same song
    (original mix vs. Demucs stem sum), i.e. highly correlated — equal-power
    weights would bulge up to +3 dB mid-seam on correlated signals, while
    linear weights sum transparently.
    """
    n = len(from_sig)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return (from_sig * (1.0 - t) + to_sig * t).astype(np.float32)


def _match_stem_level(
    stems: Dict[str, Optional[np.ndarray]], song: np.ndarray, start: int, length: int,
) -> None:
    """Scale `stems` in place so their sum is as loud as `song` over one stretch.

    Needs all four stems: fewer never add up to the song.
    """
    if any(stems.get(s) is None for s in _STEM_NAMES):
        return
    start = max(0, start)
    ref = song[start : start + length]
    if len(ref) == 0:
        return
    total = sum(_pad_or_trim(stems[s][start : start + length], len(ref)) for s in _STEM_NAMES)
    level_song, level_sum = float(np.sqrt(np.mean(ref ** 2))), float(np.sqrt(np.mean(total ** 2)))
    if min(level_song, level_sum) < 1e-5:   # silence says nothing about the level
        return
    gain = min(level_song / level_sum, 4.0)   # never lift a near silent stretch by much
    for s in _STEM_NAMES:
        stems[s] = stems[s] * gain


def _pad_or_trim(audio: np.ndarray, target_samples: int) -> np.ndarray:
    """Pad with zeros or trim to exactly target_samples."""
    n = len(audio)
    if n == target_samples:
        return audio
    if n < target_samples:
        return np.concatenate([audio, np.zeros(target_samples - n, dtype=audio.dtype)])
    return audio[:target_samples]
