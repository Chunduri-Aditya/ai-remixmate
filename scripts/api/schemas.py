"""
scripts/api/schemas.py — Pydantic request/response models for the RemixMate API.

All JSON shapes in and out of the API are defined here. Keeping them separate
from the route logic makes it easy to generate OpenAPI docs and write tests.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import PurePath
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class JobStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    DONE      = "done"
    FAILED    = "failed"
    CANCELLED = "cancelled"


class JobType(str, Enum):
    DOWNLOAD   = "download"
    DJ_REMIX   = "dj_remix"
    SEPARATE   = "separate"
    ANALYZE    = "analyze"


class FeedbackEventType(str, Enum):
    """SELF_IMPROVING_DJ_RESEARCH.md §3's feedback_events.event_type values —
    kept in sync with scripts/core/feedback_store.py's VALID_EVENT_TYPES."""
    PLAY_START   = "play_start"
    SKIP         = "skip"
    COMPLETE     = "complete"
    REPLAY       = "replay"
    REORDER      = "reorder"
    RERENDER     = "rerender"
    THUMBS_UP    = "thumbs_up"
    THUMBS_DOWN  = "thumbs_down"


# Choices a request may name. Anything else is a 422, so a typo cannot fall
# through to a silent default inside a render.
DemucsModel = Literal["htdemucs", "htdemucs_ft", "mdx_extra"]


# ---------------------------------------------------------------------------
# Shared / utility
# ---------------------------------------------------------------------------

class SongInfo(BaseModel):
    name: str
    path: str = ""
    size_mb: float
    has_full_wav: bool
    has_stems: bool = False
    stems: List[str] = []
    has_analysis: bool = False
    license_type: Optional[str] = None
    source: Optional[str] = None
    # Attribution for the shared CC catalogue — from license.json, rendered as a
    # credit line in Library Atlas / Mix Vault.
    artist_name: Optional[str] = None
    license_ccurl: Optional[str] = None
    last_accessed: Optional[float] = None
    # Populated from meta.json when has_analysis is True — these are what
    # Mix Deck / Library Atlas actually render (BPM, Key, Camelot, Energy).
    # Previously absent from this model entirely, so the frontend's
    # songInfo?.bpm / .key / .camelot / .energy / .has_stems always read
    # undefined regardless of whether the song had been analyzed.
    bpm: Optional[float] = None
    key: Optional[str] = None
    mode: Optional[str] = None
    camelot: Optional[str] = None
    energy: Optional[float] = None
    genre: Optional[str] = None
    duration: Optional[float] = None

    @field_validator("path")
    @classmethod
    def _path_basename_only(cls, v: str) -> str:
        """Keep only the song directory name so no absolute path reaches a client."""
        return PurePath(v).name if v else v


class StorageStatusResponse(BaseModel):
    """Backs the Storage panel — wraps scripts/core/library.py:LibraryManager,
    which already implements pruning + LRU eviction but was previously never
    exposed through the API."""
    library_dir: str
    outputs_dir: str
    total_songs: int
    total_size_gb: float
    cap_gb: float
    within_cap: bool
    songs_with_full_wav: int       # still have the un-pruned source WAV
    songs_stems_only: int          # already pruned — stems only
    prune_on_download: bool
    keep_raw_after_separation: bool


class StoragePruneResponse(BaseModel):
    """``dry_run`` true: nothing was deleted, the lists say what would be."""
    pruned: List[str] = []
    freed_mb: float = 0.0
    dry_run: bool = True


class StorageEvictResponse(BaseModel):
    evicted: List[str] = []
    dry_run: bool = False
    size_before_gb: float = 0.0
    size_after_gb: float = 0.0


class MixStorageResponse(BaseModel):
    """Per-user rendered-mix footprint — the acting user's outputs/<uid>/ only."""
    outputs_dir: str
    mix_count: int
    total_size_mb: float
    oldest_mix_age_days: Optional[float] = None
    newest_mix_age_days: Optional[float] = None
    max_age_days: int
    max_count: int
    within_cap: bool


class MixSweepResponse(BaseModel):
    removed: List[str] = []
    removed_by_ttl: List[str] = []
    removed_by_cap: List[str] = []
    kept: int = 0
    freed_mb: float = 0.0
    dry_run: bool = True


class ProcessingStatusResponse(BaseModel):
    """Segregates the library into processing buckets for the live Operations panel."""
    fully_processed: List[str] = []   # stems + analysis both done
    stems_only: List[str] = []        # stems done, analysis not run yet
    analysis_only: List[str] = []     # analysis done but stems missing (unusual — re-download)
    unprocessed: List[str] = []       # neither stems nor analysis
    total: int = 0
    generated_at: float = 0.0


class CompatibilityResult(BaseModel):
    song_a: str
    song_b: str
    compatible: bool
    overall: float = Field(..., ge=0.0, le=1.0)
    bpm_score: float = Field(..., ge=0.0, le=1.0)
    key_score: float = Field(..., ge=0.0, le=1.0)
    energy_score: float = Field(..., ge=0.0, le=1.0)
    genre_proximity: float = Field(0.5, ge=0.0, le=1.0)
    timbral_similarity: float = Field(0.5, ge=0.0, le=1.0)
    vocal_clash_penalty: float = Field(0.0, ge=0.0, le=1.0)
    bpm_a: float
    bpm_b: float
    camelot_a: Optional[str] = None
    camelot_b: Optional[str] = None
    genre_a: Optional[str] = None
    genre_b: Optional[str] = None


class GenreResult(BaseModel):
    song: str
    genre: str
    confidence: float
    runner_up: Optional[str] = None
    bpm: Optional[float] = None


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

class JobResponse(BaseModel):
    job_id: str
    status: str          # normalised uppercase: PENDING|RUNNING|COMPLETED|FAILED|CANCELLED
    job_type: JobType
    created_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    progress: float = Field(0.0, ge=0.0, le=1.0, description="0.0–1.0")
    message: str = ""
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    eta_sec: Optional[int] = Field(None, description="Estimated seconds remaining")
    meta: Dict[str, Any] = Field(
        default_factory=dict,
        description="What the job was asked to do (songs, request, preview flag); the event stream sends the same",
    )


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------

class DownloadRequest(BaseModel):
    query: str = Field(..., description="YouTube Music URL or search query")
    name: Optional[str] = Field(None, description="Override output filename")
    separate: bool = Field(
        True,
        description="Run Demucs after download — always True by default (auto-stem pipeline)",
    )
    auto_analyze: bool = Field(
        True,
        description="Run BPM/key/structure analysis right after stems finish, so the song "
                     "is fully remix-ready (stemmed + analyzed) the moment it lands in the library.",
    )


class BatchDownloadRequest(BaseModel):
    queries: List[str] = Field(
        ..., min_length=1, max_length=100,
        description="List of search queries or URLs — one track each",
    )
    separate: bool = Field(
        True,
        description="Run Demucs on every track after download (default: True)",
    )
    auto_analyze: bool = Field(
        True,
        description="Run BPM/key/structure analysis on every track right after its stems finish.",
    )


class PlaylistDownloadRequest(BaseModel):
    url: str = Field(..., description="YouTube / YouTube Music playlist URL")
    separate: bool = Field(
        True,
        description="Run Demucs on every track after download (default: True)",
    )
    limit: Optional[int] = Field(
        None, ge=1, le=200,
        description="Max number of tracks to download (default: all)",
    )
    auto_analyze: bool = Field(
        True,
        description="Run BPM/key/structure analysis on every track right after its stems finish.",
    )


class StemSplitRequest(BaseModel):
    song: str = Field(..., description="Song name in library (must have full.wav)")
    enhance: bool = Field(True, description="Run audio enhancement chain before Demucs")
    model: Optional[DemucsModel] = Field(None, description="Demucs model; null = `separation.model` in the config")


class BatchStemSplitRequest(BaseModel):
    songs: Optional[list] = Field(
        None,
        description="List of song names to split. Pass null/empty to split ALL library songs.",
    )
    enhance: bool = Field(True, description="Run audio enhancement before each split")
    model: Optional[DemucsModel] = Field(None, description="Demucs model; null = `separation.model` in the config")
    skip_existing: bool = Field(True, description="Skip songs that already have vocals.wav")


# key_detection._VALID_PROFILES
KeyProfile = Literal["ks", "edma", "edmm", "auto"]
TransitionEffect = Literal["auto", "echo", "filter", "reverb", "none", "stepped"]
BridgeBeatMode = Literal["none", "auto", "file"]
# The keys of scripts/core/beat_synth.py::_PATTERNS
BridgeBeatGenre = Literal[
    "auto", "techno", "house", "hiphop", "trap", "dnb", "ambient", "rnb", "pop", "rock", "jazz",
]
_BARS_HELP = "8 | 16 | 32; null = chosen from the tempo gap and `dj.default_transition_bars`"


class DJRemixRequest(BaseModel):
    song_a: str = Field(..., description="Name of first song (must exist in library)")
    song_b: str = Field(..., description="Name of second song (must exist in library)")
    transition_bars: Optional[int] = Field(None, ge=8, le=64, description=_BARS_HELP)

    # Bridge beat options
    bridge_beat_mode: BridgeBeatMode = Field(
        "none",
        description="'none' | 'auto' (Python synthesis) | 'file' (user-supplied WAV)",
    )
    bridge_beat_genre: BridgeBeatGenre = Field(
        "auto",
        description="Genre preset for auto beat synthesis",
    )
    bridge_beat_intensity: float = Field(
        0.38,
        ge=0.0, le=1.0,
        description="Peak gain of the bridge beat layer (0 = silent, 1 = full)",
    )
    bridge_beat_path: Optional[str] = Field(
        None,
        description="Beat file name relative to the user outputs dir, .wav or .flac "
        "(as returned by /beat/upload; used when mode='file')",
    )
    transition_effect: TransitionEffect = Field(
        "auto",
        description="Effect on the outgoing track: 'auto' | 'echo' | 'filter' | 'reverb' | 'none' | "
        "'stepped'. 'stepped' quantizes the stem crossfade to one equal-power "
        "step per beat instead of a smooth sweep; it applies only when "
        "both songs have stems, where it and 'auto' add no exit effect.",
    )


class RemixFeedbackRequest(BaseModel):
    """One verdict on a rendered mix/preview — trains the spectral match weights."""
    session_id: str = Field(..., description="session_id from a dj_remix/preview job result")
    liked: bool = Field(..., description="True = good mix (👍), False = bad mix (👎)")


class RemixFeedbackResponse(BaseModel):
    updated: bool
    reason: Optional[str] = None
    liked: Optional[bool] = None
    n_updates: Optional[int] = None
    weights_min: Optional[float] = None
    weights_max: Optional[float] = None


class DJChainRequest(BaseModel):
    songs: List[str] = Field(
        ...,
        min_length=2,
        max_length=8,
        description="Ordered list of 2–8 song names (must exist in library)",
    )
    transition_bars: Optional[int] = Field(None, ge=8, le=64, description=_BARS_HELP)

    # Bridge beat options (applied to every transition in the chain)
    bridge_beat_mode: BridgeBeatMode = Field("none", description="'none' | 'auto' | 'file'")
    bridge_beat_genre: BridgeBeatGenre = Field("auto", description="Genre preset for auto beat synthesis")
    bridge_beat_intensity: float = Field(0.38, ge=0.0, le=1.0)
    bridge_beat_path: Optional[str] = Field(
        None, description="Beat file name relative to the user outputs dir, .wav or .flac (mode='file')"
    )
    transition_effect: TransitionEffect = Field(
        "auto",
        description="Effect on the outgoing track: 'auto' | 'echo' | 'filter' | 'reverb' | 'none' | "
        "'stepped'. 'stepped' quantizes the stem crossfade to one equal-power "
        "step per beat instead of a smooth sweep; it applies only when "
        "both songs have stems, where it and 'auto' add no exit effect.",
    )


class DJPreviewRequest(BaseModel):
    """Lightweight request to render a transition-only preview (no full mix)."""
    song_a: str = Field(..., description="Name of first song (must exist in library)")
    song_b: str = Field(..., description="Name of second song (must exist in library)")
    transition_bars: Optional[int] = Field(None, ge=8, le=64, description=_BARS_HELP)
    transition_effect: TransitionEffect = Field(
        "auto",
        description="Effect on the outgoing track: 'auto' | 'echo' | 'filter' | 'reverb' | 'none' | "
        "'stepped'. 'stepped' quantizes the stem crossfade to one equal-power "
        "step per beat instead of a smooth sweep; it applies only when "
        "both songs have stems, where it and 'auto' add no exit effect.",
    )


class CompatibilityRequest(BaseModel):
    song_a: str = Field(..., description="Song name or search query")
    song_b: str = Field(..., description="Song name or search query")
    artist_a: str = ""
    artist_b: str = ""


class AnalyzeRequest(BaseModel):
    song: str = Field(..., description="Song name (must exist in library)")


class CrateCreateRequest(BaseModel):
    """Body for POST /crates. Typed so a non-string `name` is a 422, not a 500."""
    name: str = Field(..., description="Crate display name")


class CrateRenameRequest(BaseModel):
    """Body for PATCH /crates/{crate_id}."""
    name: str = Field(..., description="New crate display name")


class CrateAddSongRequest(BaseModel):
    """Body for POST /crates/{crate_id}/songs."""
    song_name: str = Field(..., description="Song name to add to the crate")


class SongTagRequest(BaseModel):
    """Body for POST /library/{song_name}/tags."""
    tag: str = Field(..., description="Tag to attach to the song")


# ---------------------------------------------------------------------------
# Music intelligence result models
# ---------------------------------------------------------------------------

class MusicVectorResponse(BaseModel):
    """Detailed per-track music intelligence features."""
    key:               Optional[str]        = None
    mode:              Optional[str]        = None   # "major" | "minor"
    camelot:           Optional[str]        = None   # e.g. "8B"
    key_confidence:    Optional[float]      = None   # 0–1
    danceability:      Optional[float]      = None   # 0–1
    vocal_density:     Optional[float]      = None   # 0–1
    vocal_mean_pitch_hz:   Optional[float]  = None   # Hz, from vocal_analyzer.py
    vocal_voiced_fraction: Optional[float]  = None   # 0–1, from vocal_analyzer.py
    spectral_centroid_hz: Optional[float]   = None
    chord_sequence:    List[str]            = []
    drop_position_sec: Optional[float]      = None


class BeatInfo(BaseModel):
    """One beat from dj_analysis.Beat."""
    index:       int
    time:        float    # seconds
    bar:         int      # 0-based bar this beat falls in
    beat_in_bar: int       # 1–4


class SectionInfo(BaseModel):
    """One labelled section from dj_analysis.Section, including its
    per-phrase key (DJ_ENGINE_IMPROVEMENT_PLAN.md §1.3) — "" / 0.0 means
    the local key wasn't confidently detected for this phrase."""
    type:           str    # "intro" | "verse" | "chorus" | "drop" | "break" | "outro" | "build"
    start_bar:      int
    end_bar:        int    # exclusive
    start_time:     float
    end_time:       float
    avg_energy:     float  # 0–1
    avg_spectral:   float  # 0–1
    key_name:       str    = ""
    mode:           str    = ""
    camelot:        str    = ""
    key_confidence: float  = 0.0


class KeySegmentInfo(BaseModel):
    """One entry from key_detection.detect_key_segments() — finer-grained
    than SectionInfo's per-section key: fixed 30 s windows at 50% overlap
    across the whole track, independent of section boundaries."""
    start_time: float
    key_name:   str
    mode:       str
    camelot:    str
    confidence: float


class StructureV1Response(BaseModel):
    """
    GET /analysis/v1/{name}/structure — DJ_ENGINE_IMPROVEMENT_PLAN.md §3.1.

    Versioned so later changes to dj_analysis.py's SongStructure data model
    (a "current"-engine-only construct — see DEVELOPING.md's "Two mixing
    engines") don't silently change this response shape out from under
    external consumers; a breaking change should ship as /analysis/v2/...
    instead of mutating this one.
    """
    version:        str = "v1"
    song:           str
    bpm:            float
    duration:       float   # seconds
    total_bars:     int
    key_name:       str     = ""
    mode:           str     = ""
    camelot:        str     = ""
    key_confidence: float   = 0.0
    bars:           List[Tuple[float, float]] = []   # (start_s, end_s) per bar
    beats:          List[BeatInfo]            = []
    sections:       List[SectionInfo]         = []
    key_segments:   List[KeySegmentInfo]      = []
    downbeat_times: List[float]               = []


class FeedbackEventRequest(BaseModel):
    """POST /feedback/event body — SELF_IMPROVING_DJ_RESEARCH.md §3, Stage A.

    Fire-and-forget from the frontend's perspective: the audio player and DJ
    Widget log these on play/skip/complete/replay without blocking playback.
    `context` is optional — when omitted and `job_id` is given, the route
    backfills it from that job's stored request/result (transition_bars,
    effect, harmonic_score, transition_confidence) so callers that only have
    a job_id handy don't need to re-assemble those fields themselves.
    """
    event_type:   FeedbackEventType
    song_a:       str                     = Field(..., max_length=200)
    song_b:       Optional[str]           = Field(None, max_length=200)
    job_id:       Optional[str]           = Field(None, max_length=200)
    position_sec: Optional[float]         = Field(None, ge=0.0)
    context:      Optional[Dict[str, Any]] = None

    @field_validator("context")
    @classmethod
    def _cap_context(cls, v: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Reject a context above 8 KB serialized."""
        if v is not None and len(json.dumps(v, default=str).encode()) > 8 * 1024:
            raise ValueError("context must be at most 8 KB serialized")
        return v


class FeedbackEventResponse(BaseModel):
    event_id: str
    logged:   bool = True


class FeedbackSummaryResponse(BaseModel):
    """GET /feedback/summary — raw aggregates only, no scoring. Stage B's
    skip-rate-vs-compatibility-score correlation analysis runs offline
    against the underlying event log, not against this endpoint."""
    total_events:    int
    by_event_type:   Dict[str, int]
    by_song:         Dict[str, Dict[str, int]]
    by_song_pair:    Dict[str, Dict[str, int]]
    oldest_event_at: Optional[float] = None
    newest_event_at: Optional[float] = None


class QualityReportResponse(BaseModel):
    """Post-mastering quality report."""
    lufs_integrated:   float
    lufs_target:       float
    lufs_gain_applied: float
    peak_dbfs:         float
    has_clipping:      bool
    clip_count:        int
    dynamic_range_db:  float
    passed:            bool
    notes:             List[str] = []


class TransitionScoreResponse(BaseModel):
    """AI-computed transition compatibility score."""
    overall:          float = Field(..., ge=0.0, le=1.0)
    beat_alignment:   float = Field(..., ge=0.0, le=1.0)
    harmonic_match:   float = Field(..., ge=0.0, le=1.0)
    energy_smoothness: float = Field(..., ge=0.0, le=1.0)
    vocal_clash:      float = Field(..., ge=0.0, le=1.0)
    vocal_clash_penalty: float = 0.0
    camelot_a:        Optional[str] = None
    camelot_b:        Optional[str] = None
    key_a:            Optional[str] = None
    key_b:            Optional[str] = None
    recommended_transition_bars: int = 16
    notes:            List[str] = []


# Add transition_effect option to DJRemixRequest (extend existing model below)

# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------

class LibraryStats(BaseModel):
    total_songs: int
    total_size_gb: Optional[float] = Field(None, description="null when asked with sizes=false")
    cap_gb: float
    within_cap: Optional[bool] = Field(None, description="null when asked with sizes=false")
    songs_with_stems: int


class LibraryListResponse(BaseModel):
    stats: LibraryStats
    songs: List[SongInfo]


# ---------------------------------------------------------------------------
# RAG index similarity
# ---------------------------------------------------------------------------

class SimilarSongBreakdown(BaseModel):
    """Per-dimension similarity sub-scores for a single search result."""
    bpm_sim:    float = Field(..., ge=0, le=1)
    key_sim:    float = Field(..., ge=0, le=1)
    energy_sim: float = Field(..., ge=0, le=1)
    rhythm_sim: float = Field(..., ge=0, le=1)
    timbre_sim: float = Field(..., ge=0, le=1)


class SimilarSongResult(BaseModel):
    """One result from the RAG vector similarity search."""
    name:          str
    score:         float = Field(..., ge=0, le=1, description="Weighted cosine similarity")
    bpm:           Optional[float] = None
    key:           Optional[str]   = None
    mode:          Optional[str]   = None
    camelot:       Optional[str]   = None
    genre:         Optional[str]   = None
    danceability:  Optional[float] = None
    vocal_density: Optional[float] = None
    breakdown:     Optional[SimilarSongBreakdown] = None


class SimilarSongsResponse(BaseModel):
    source:    str
    similar:   List[SimilarSongResult]
    engine:    str = "rag_vector"


# ---------------------------------------------------------------------------
# Stem compression
# ---------------------------------------------------------------------------

class CompressStemsRequest(BaseModel):
    song:       str  = Field(..., description="Song name in library")
    delete_wav: bool = Field(True, description="Delete WAV source after successful FLAC encode")


class BatchCompressStemsRequest(BaseModel):
    songs:          Optional[List[str]] = Field(
        None,
        description="Song names to compress. Pass null for all library songs.",
    )
    delete_wav:     bool = Field(True,  description="Delete WAV files after FLAC encode")
    skip_existing:  bool = Field(True,  description="Skip songs that already have FLAC stems")


# ---------------------------------------------------------------------------
# Library initialisation pipeline
# ---------------------------------------------------------------------------

class InitializeLibraryRequest(BaseModel):
    enhance:      bool = Field(True,        description="Enhance audio before stem split")
    model:        Optional[DemucsModel] = Field(None, description="Demucs model; null = `separation.model` in the config")
    delete_wav:   bool = Field(True,        description="Delete WAV stems after FLAC encode")
    run_compress: bool = Field(True,        description="Run FLAC compression after splitting")
    run_index:    bool = Field(True,        description="Rebuild RAG index after compression")


class DeleteBatchRequest(BaseModel):
    """Body for POST /library/delete-batch — the bulk-delete counterpart to
    DELETE /library/{name}, used by the "Scan for broken songs" results panel
    so confirming N deletions doesn't require N sequential requests."""
    names: List[str] = Field(..., description="Song names to delete from the library")


# ---------------------------------------------------------------------------
# Instrument Lab — stem swap experiments
# ---------------------------------------------------------------------------

class InstrumentLabRequest(BaseModel):
    songs:            List[str] = Field(..., max_length=4, description="2 to 4 song names (must have stems)")
    mode:             Literal["targeted", "all"] = Field("targeted", description="'all' for full permutation, 'targeted' for single-stem swaps")
    swap_stems:       Optional[List[Literal["vocals", "drums", "bass", "other"]]] = Field(None, description="Which stems to swap (targeted mode only)")
    target_duration:  Optional[float] = Field(None, le=300, description="Trim each combo to N seconds, at most 300 (None = full length)")
    include_pure:     bool = Field(False, description="Include combos where all stems come from one song")

    @model_validator(mode="after")
    def _all_mode_fits_one_hour(self):
        """'all' renders songs^4 files: 4 songs make 256."""
        combos = len(self.songs) ** 4
        if self.mode == "all" and combos * (self.target_duration or float("inf")) > 3600:
            raise ValueError(
                f"mode 'all' with {len(self.songs)} songs makes {combos} mixes; set "
                f"target_duration to at most {3600 // max(combos, 1)} seconds")
        return self


# ---------------------------------------------------------------------------
# AI Studio — Style Transfer (MusicGen)
# ---------------------------------------------------------------------------

class StyleTransferRequest(BaseModel):
    song_name: str = Field(..., description="Library song to use as melody source")
    description: str = Field(
        ...,
        description=(
            "Text style prompt for MusicGen. "
            "Example: 'dark melodic techno 128 BPM heavy sub-bass melancholic chords'"
        ),
    )
    duration_sec: float = Field(
        15.0, ge=4.0, le=30.0,
        description="Length of generated audio in seconds (max 30 on 16 GB RAM)",
    )
    source_stem: str = Field(
        "full",
        description="Stem to extract melody from: 'full' | 'vocals' | 'other' | 'bass'",
    )
    source_start_sec: float = Field(0.0, ge=0.0, description="Offset into source audio")
    source_clip_sec: float = Field(
        15.0, ge=4.0, le=30.0,
        description="How many seconds of source audio to use as melody reference",
    )
    guidance_scale: float = Field(3.0, ge=1.0, le=10.0, description="CFG guidance strength")
    temperature: float = Field(1.0, ge=0.1, le=2.0, description="Sampling temperature")
    top_k: int = Field(250, ge=1, le=1000)
    seed: Optional[int] = Field(None, description="Random seed (null = random)")
    output_format: str = Field("wav", description="'wav' or 'flac'")


class StyleTransferResponse(BaseModel):
    """Response from a completed style transfer job."""
    song_name: str
    description: str
    output_path: Optional[str] = None
    audio_url: Optional[str] = None
    duration_sec: float = 0.0
    lufs: float = 0.0
    source_key: Optional[str] = None
    source_camelot: Optional[str] = None
    generation_time_sec: float = 0.0
    method: str = "musicgen-melody"


# ---------------------------------------------------------------------------
# AI Studio — VampNet Inpainting
# ---------------------------------------------------------------------------

class InpaintRequest(BaseModel):
    song_a: str = Field(..., description="Outgoing track (tail will be used as prefix context)")
    song_b: str = Field(..., description="Incoming track (head will be used as suffix context)")
    mask_type: str = Field(
        "prefix_suffix",
        description=(
            "Mask strategy: "
            "'prefix_suffix' (keep A tail + B head, inpaint gap) | "
            "'periodic' (rhythmic anchor every P tokens) | "
            "'beat_driven' (keep beat positions) | "
            "'compression' (keep coarse codebooks only)"
        ),
    )
    prefix_bars: int = Field(4, ge=1, le=16, description="Bars from song_a end to use as prefix")
    suffix_bars: int = Field(4, ge=1, le=16, description="Bars from song_b start to use as suffix")
    periodic_prompt: int = Field(4, ge=1, le=16, description="Keep every N-th token (periodic mode)")
    n_codebooks_to_keep: int = Field(3, ge=1, le=8, description="Coarse codebooks to preserve (compression mode)")
    sampling_steps: int = Field(36, ge=8, le=128, description="VampNet decoding passes (more = better quality)")
    rand_mask_intensity: float = Field(0.7, ge=0.0, le=1.0, description="Fraction of non-anchor tokens to mask")
    source_stem: str = Field("full", description="Stem to use: 'full' | 'vocals' | 'other' | 'bass' | 'drums'")
    bpm: Optional[float] = Field(None, ge=40.0, le=250.0, description="BPM override (null = auto-detect)")
    output_format: str = Field("wav", description="'wav' or 'flac'")


class InpaintResponse(BaseModel):
    """Response from a completed inpainting job."""
    song_a: str
    song_b: str
    output_path: Optional[str] = None
    audio_url: Optional[str] = None
    method: str = "vampnet"    # "vampnet" | "cosine_fallback"
    duration_sec: float = 0.0
    lufs: float = 0.0
    generation_time_sec: float = 0.0
    metadata: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# AI Studio — Tokenization
# ---------------------------------------------------------------------------

class TokenizeRequest(BaseModel):
    song_name: str = Field(..., description="Library song to tokenize")
    codec: str = Field("encodec", description="'encodec' (24kHz) or 'dac' (44.1kHz)")
    bandwidth: float = Field(6.0, description="EnCodec bandwidth in kbps (1.5, 3, 6, 12, 24)")


class TokenizeResponse(BaseModel):
    song_name: str
    codec: str
    stems: List[str] = []
    total_tokens: int = 0
    token_rate_hz: float = 0.0
    num_codebooks: int = 0
    codebook_size: int = 0
    success: bool = True
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# AI Studio — Model status
# ---------------------------------------------------------------------------

class ModelInfo(BaseModel):
    name: str
    loaded: bool
    vram_estimate_gb: float
    description: str
    last_used: float = 0.0


class ModelStatusResponse(BaseModel):
    device: str
    mps_allocated_gb: float = 0.0
    max_vram_gb: float = 12.0
    models: List[ModelInfo] = []
