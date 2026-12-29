/* ============================================================
   AI RemixMate — Shared TypeScript types
   Mirror of FastAPI schemas; kept in sync manually.
   ============================================================ */

// --- Feedback telemetry (SELF_IMPROVING_DJ_RESEARCH.md §3, Stage A) ---
// Mirrors scripts/api/schemas.py's FeedbackEventType.

export type FeedbackEventType =
  | 'play_start'
  | 'skip'
  | 'complete'
  | 'replay'
  | 'reorder'
  | 'rerender'
  | 'thumbs_up'
  | 'thumbs_down'

// --- Job types ---

export type JobStatus = 'PENDING' | 'RUNNING' | 'COMPLETED' | 'FAILED' | 'CANCELLED'

export interface Job {
  job_id: string
  status: JobStatus
  type: string
  progress: number          // 0–100
  message: string
  created_at: string        // ISO
  updated_at: string        // ISO
  result?: Record<string, unknown>
  error?: string
  meta?: Record<string, unknown>
}

// --- Library ---

export interface SongInfo {
  name: string
  path: string
  has_stems: boolean
  has_analysis: boolean
  bpm?: number
  key?: string
  camelot?: string
  duration?: number         // seconds
  genre?: string
  energy?: number           // 0–1
  embedding?: number[]
  stems?: string[]          // e.g. ['vocals', 'drums', 'bass', 'other']
  // Attribution — populated at catalogue ingest (scripts/core/license.py)
  artist_name?: string
  license_type?: string     // 'cc_by' | 'cc0' | 'public_domain' | ...
  license_ccurl?: string    // canonical CC deed URL
}

export interface BrokenSong {
  name: string
  reasons: string[]
}

// Matches scripts/api/schemas.py:ProcessingStatusResponse
export interface ProcessingStatus {
  fully_processed: string[]
  stems_only: string[]
  analysis_only: string[]
  unprocessed: string[]
  total: number
  generated_at: number
}

// Matches scripts/api/schemas.py:StorageStatusResponse / StoragePruneResponse / StorageEvictResponse
export interface StorageStatus {
  library_dir: string
  outputs_dir: string
  total_songs: number
  total_size_gb: number
  cap_gb: number
  within_cap: boolean
  songs_with_full_wav: number
  songs_stems_only: number
  prune_on_download: boolean
  keep_raw_after_separation: boolean
}

export interface StoragePruneResult {
  pruned: string[]
  freed_mb: number
  dry_run: boolean
}

export interface StorageEvictResult {
  evicted: string[]
  dry_run: boolean
  size_before_gb: number
  size_after_gb: number
}

// --- Analysis ---

export interface CompatMatch {
  name: string
  score: number          // 0–100, already filtered to min_score by the API
  key_score: number
  bpm_score: number
  energy_score: number
  bpm: number
  camelot?: string
  key_info?: string
}

export interface CompatMatchesResponse {
  song: string
  min_score: number
  matches: CompatMatch[]
  scored: number
  skipped_unanalyzed: number
}

export interface CompatibilityResult {
  song_a: string
  song_b: string
  compatible: boolean
  overall: number           // 0–1 composite score
  bpm_score: number         // 0–1
  key_score: number         // 0–1
  energy_score: number      // 0–1
  genre_proximity?: number      // 0–1, neutral 0.5 when genre data missing
  timbral_similarity?: number   // 0–1, neutral 0.5 when spectral data missing
  vocal_clash_penalty?: number  // 0–1 subtracted from overall, 0 when vocal data missing
  bpm_a: number
  bpm_b: number
  camelot_a?: string
  camelot_b?: string
  genre_a?: string
  genre_b?: string
}

export interface Recommendation {
  name: string
  bpm?: number
  bpm_score?: number
  overall?: number
  score?: number
  reason?: string
}

/** Result row from /library/similar — 35-dim RAG vector match. */
export interface SimilarTrack {
  name: string
  score: number
  bpm?: number
  key?: string
  mode?: string
  camelot?: string
  genre?: string
  breakdown?: Record<string, number>
}

/** Result row from /library/crate-search — CLAP 512-D semantic search
    (or the 35-D fallback when laion_clap isn't installed server-side). */
export interface CrateSearchResult {
  name: string
  score: number
  bpm?: number | null
  key?: string | null
  camelot?: string | null
  energy?: number | null
  backend: string
}

// --- Remix ---

export interface DJRemixRequest {
  song_a: string
  song_b: string
  transition_bars?: number
  transition_effect?: string
  bridge_beat_mode?: string
  bridge_beat_genre?: string
  bridge_beat_intensity?: number
}

export interface DJPreviewRequest {
  song_a: string
  song_b: string
  transition_bars?: number
  transition_effect?: string
}

// --- Crates ---

export interface Crate {
  crate_id: string
  name: string
  song_count: number
  created_at: string
}

// --- SSE events ---

export type SSEEventType =
  | 'heartbeat'
  | 'job_created'
  | 'job_updated'
  | 'job_completed'
  | 'job_failed'
  | 'job_cancelled'
  | 'library_changed'
  | 'system_status'

export interface SSEEvent<T = unknown> {
  type: SSEEventType
  data: T
  ts: string                // ISO timestamp
}

export interface HeartbeatData {
  uptime_seconds?: number
  active_jobs: number
  clients: number
  machine_profile?: MachineProfile
}

// --- Machine profile ---

export interface MachineProfile {
  hostname: string
  platform: string
  cpu_model: string
  cpu_cores_physical: number
  cpu_cores_logical: number
  ram_gb: number
  gpu_backend: 'cuda' | 'mps' | 'cpu'
  gpu_name?: string
  gpu_vram_gb?: number
  demucs_device: string
  recommended_batch_size: number
  tier: 'low' | 'mid' | 'high' | 'pro'
}

// --- Health ---

export interface HealthStatus {
  status: 'ok' | 'degraded' | 'down'
  version?: string
  uptime_seconds?: number
}

// --- Features (GET /features) ---

export interface Features {
  auth: boolean
  stem_split: boolean
  generative: boolean
  license_enforce: boolean
  spectral_learning: boolean
  operator: boolean
}

// --- Navigation ---

export type NavDestination =
  | 'mission-control'
  | 'library-atlas'
  | 'mix-deck'
  | 'set-builder'
  | 'signal-search'
  | 'ai-lab'
  | 'mix-vault'
  | 'operations'
  | 'widget'
