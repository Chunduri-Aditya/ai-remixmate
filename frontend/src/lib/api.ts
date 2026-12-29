/* ============================================================
   AI RemixMate — API client
   Thin wrapper around fetch; base URL resolved via Vite proxy.
   All requests go to /api/* which Vite forwards to FastAPI.
   ============================================================ */

import type {
  Job,
  SongInfo,
  ProcessingStatus,
  StorageStatus,
  StoragePruneResult,
  StorageEvictResult,
  CompatibilityResult,
  CompatMatchesResponse,
  FeedbackEventType,
  Recommendation,
  SimilarTrack,
  CrateSearchResult,
  DJRemixRequest,
  DJPreviewRequest,
  Crate,
  HealthStatus,
  Features,
} from '@/types'

// In dev the Vite proxy rewrites /api/* → http://localhost:8000/*.
// In static builds (GitHub Pages) VITE_API_BASE points straight at the
// locally running backend, e.g. http://localhost:8000.
import { getAccessToken } from './supabase'

const BASE = import.meta.env.VITE_API_BASE || '/api'

export const EVENTS_URL = import.meta.env.VITE_EVENTS_URL || `${BASE}/events/stream`

const DEFAULT_TIMEOUT_MS = 30_000

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    public readonly path: string,
    message: string,
  ) {
    super(`[${status}] ${path}: ${message}`)
    this.name = 'ApiError'
    this.body = message
  }

  readonly body: string
}

const STATUS_TEXT: Record<number, string> = {
  0: 'The server took too long to answer. Try again.',
  403: 'Your account may not do that.',
  404: 'Not found.',
  429: 'Too many jobs at once. Wait for one to finish.',
}

/** The sentence to show a person. The API's own `detail` text when it sent
 *  one, else a plain line for the status; never the raw JSON or proxy HTML. */
export function errorText(error: unknown, fallback = 'Request failed'): string {
  if (!(error instanceof ApiError)) {
    return error instanceof Error && error.message ? error.message : fallback
  }
  try {
    const detail = (JSON.parse(error.body) as { detail?: unknown }).detail
    if (typeof detail === 'string' && detail) return detail
    // A 422 lists one entry per bad field.
    if (Array.isArray(detail)) {
      const lines = detail
        .map((d: { loc?: unknown[]; msg?: string }) => `${d.loc?.slice(-1)[0] ?? 'value'}: ${d.msg ?? 'invalid'}`)
      if (lines.length > 0) return lines.join('; ')
    }
  } catch { /* not JSON */ }
  if (error.status === 0 && !error.body.startsWith('request timed out')) return error.body
  return STATUS_TEXT[error.status]
    ?? (error.status >= 500 ? `The server had a problem (${error.status}).` : `${fallback} (${error.status}).`)
}

// Called on any 401 from a gated route — the session lapsed server-side.
// AuthProvider registers a handler that drops the session and shows the login
// screen. No-op when auth is off.
let onUnauthorized: (() => void) | null = null
export function setUnauthorizedHandler(fn: (() => void) | null): void {
  onUnauthorized = fn
}

// Generic fetcher — throws ApiError on non-2xx or timeout. Exported for the one
// caller that wants the Response itself (the account export is a zip).
export async function requestRaw(
  method: string,
  path: string,
  body?: unknown,
  timeoutMs: number = DEFAULT_TIMEOUT_MS,
): Promise<Response> {
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), timeoutMs)
  try {
    const headers: Record<string, string> = body ? { 'Content-Type': 'application/json' } : {}
    const token = await getAccessToken()
    if (token) headers.Authorization = `Bearer ${token}`

    const res = await fetch(`${BASE}${path}`, {
      method,
      headers,
      body: body ? JSON.stringify(body) : undefined,
      signal: ctrl.signal,
      credentials: 'include', // send the SSE session cookie / any auth cookie
    })

    if (!res.ok) {
      const text = await res.text().catch(() => res.statusText)
      if (res.status === 401) onUnauthorized?.()
      throw new ApiError(res.status, path, text)
    }

    return res
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiError(0, path, `request timed out after ${timeoutMs}ms`)
    }
    throw err
  } finally {
    clearTimeout(timer)
  }
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  return (await requestRaw(method, path, body)).json() as Promise<T>
}

const get  = <T>(path: string) => request<T>('GET', path)
const post = <T>(path: string, body?: unknown) => request<T>('POST', path, body)
const del  = <T>(path: string) => request<T>('DELETE', path)
const patch = <T>(path: string, body?: unknown) => request<T>('PATCH', path, body)

// --- Job normalization ---
// REST (/jobs, a 202 from a job route) sends `job_type`, progress 0–1 and epoch
// timestamps; SSE frames send `type`, progress 0–100 and ISO strings. Both send
// an uppercase status with COMPLETED; the lowercase forms below are older rows.
// Normalize everything to the canonical frontend Job here.

type RawJob = Record<string, unknown>

export function normalizeJob(raw: RawJob): Job {
  let status = String(raw.status ?? 'pending')
  if (status.includes('.')) status = status.split('.').pop() as string
  status = status.toUpperCase()
  if (status === 'DONE') status = 'COMPLETED'

  let type = String(raw.type ?? raw.job_type ?? '')
  if (type.includes('.')) type = type.split('.').pop() as string
  type = type.toLowerCase()

  // REST shape (has job_type) reports progress as a 0–1 fraction
  let progress = Number(raw.progress ?? 0)
  if ('job_type' in raw && progress <= 1) progress = progress * 100
  progress = Math.max(0, Math.min(100, Math.round(progress)))

  const toIso = (v: unknown): string =>
    typeof v === 'number'
      ? new Date(v * 1000).toISOString()
      : (v as string) ?? new Date().toISOString()

  return {
    job_id: String(raw.job_id),
    status: status as Job['status'],
    type,
    progress,
    message: (raw.message as string) ?? '',
    created_at: toIso(raw.created_at),
    updated_at: toIso(raw.finished_at ?? raw.started_at ?? raw.updated_at ?? raw.created_at),
    result: (raw.result as Job['result']) ?? undefined,
    error: (raw.error as string) ?? undefined,
    meta: (raw.meta as Job['meta']) ?? undefined,
  }
}

// --- Health ---

export const healthApi = {
  live:  () => get<HealthStatus>('/health/live'),
}

// --- Features ---

export const featuresApi = {
  get: () => get<Features>('/features'),
}

// --- Library ---

interface LibraryPage { songs?: SongInfo[]; stats?: { total_songs: number } }

export const libraryApi = {
  // GET /library returns { stats, songs: [...] }, at most 5000 songs a page.
  // sizes=false skips the walk over every audio file that only the storage
  // panel needs (it has its own route).
  list:    async ()     => {
    const songs: SongInfo[] = []
    for (let page = 1; ; page++) {
      const r = await get<LibraryPage>(`/library?per_page=5000&page=${page}&sizes=false`)
      songs.push(...(r.songs ?? []))
      if (!r.songs?.length || songs.length >= (r.stats?.total_songs ?? 0)) return songs
    }
  },
  count:   ()           =>
    get<LibraryPage>('/library?per_page=1&sizes=false').then((r) => r.stats?.total_songs ?? 0),
  get:     (name: string) => get<SongInfo>(`/library/${encodeURIComponent(name)}`),
  delete:  (name: string) => del<void>(`/library/${encodeURIComponent(name)}`),
  // Segregates the library into fully-processed / stems-only / analysis-only /
  // unprocessed buckets. Cheap file-existence scan — safe to poll every ~1s.
  processingStatus: () => get<ProcessingStatus>('/library/processing-status'),
  // Health-scans every song for damage (no playable audio, undecodable
  // audio, or corrupt meta.json/analysis.json) — read-only, deletes
  // nothing. Poll the returned job_id and read result.broken once COMPLETED.
  scanBroken: () => post<{ job_id: string }>('/library/scan-broken', {}),
  // Bulk-delete counterpart to libraryApi.delete — one request instead of N.
  deleteBatch: (names: string[]) =>
    post<{ deleted: string[]; failed: { name: string; error: string }[] }>(
      '/library/delete-batch',
      { names },
    ),
}

// --- Storage (size cap, pruning, eviction, library location) ---

export const storageApi = {
  status: () => get<StorageStatus>('/library/storage'),
  // Deletes the full mix of every song that already has all 4 stems. The
  // stems stay, the original file does not come back: dryRun lists what would
  // go and deletes nothing.
  prune:  (dryRun = true) =>
    post<StoragePruneResult>(`/library/storage/prune?dry_run=${dryRun}`, {}),
  // dry_run defaults true server-side; pass false explicitly to actually delete.
  evict:  (targetGb?: number, dryRun = true) =>
    post<StorageEvictResult>(
      `/library/storage/evict?dry_run=${dryRun}${targetGb ? `&target_gb=${targetGb}` : ''}`,
      {},
    ),
}

// --- Catalogue ---
// There is no in-app track acquisition. The catalogue is operator-curated CC
// audio (scripts/download.py). Browse it with libraryApi.list / libraryApi.get.

// --- Audio streaming URLs (no fetch — just URL builders) ---

export const audioApi = {
  streamUrl: (name: string) =>
    `${BASE}/library/${encodeURIComponent(name)}/audio`,
  // Download URL for DJ-software cue export (rekordbox XML or Serato MP3).
  exportCuesUrl: (name: string, fmt: 'rekordbox' | 'serato' = 'rekordbox') =>
    `${BASE}/library/${encodeURIComponent(name)}/export-cues?fmt=${fmt}`,
}

// --- Stems ---

export const stemsApi = {
  split:         (song: string, opts?: Record<string, unknown>) =>
    post<{ job_id: string }>('/stems/split', { song, ...opts }),
  stemUrl: (name: string, stem: string) =>
    `${BASE}/library/${encodeURIComponent(name)}/stems/${encodeURIComponent(stem)}`,
}

// --- Analysis ---

export const analysisApi = {
  analyze:       (song: string) =>
    post<{ job_id: string }>('/analyze', { song }),
  compatibility: (song_a: string, song_b: string) =>
    post<CompatibilityResult | { job_id: string }>('/compatibility', { song_a, song_b }),
  recommend:     (name: string, limit = 8) =>
    get<{ song: string; recommendations: Recommendation[] }>(
      `/recommend/${encodeURIComponent(name)}?limit=${limit}`,
    ).then((r) => r.recommendations),
  similar:       (name: string, k = 8) =>
    get<{ source: string; similar: SimilarTrack[] }>(
      `/library/similar/${encodeURIComponent(name)}?k=${k}`,
    ).then((r) => r.similar),
  // Strict ranked matches — full compatibility scorer, min_score on the
  // 0–100 scale, sorted best-first. 409 when the source isn't analyzed yet.
  compatibilityMatches: (name: string, minScore = 85, limit = 50) =>
    get<CompatMatchesResponse>(
      `/compatibility/matches/${encodeURIComponent(name)}?min_score=${minScore}&limit=${limit}`,
    ),
  // CLAP 512-D semantic search (falls back to 35-D index server-side when
  // laion_clap isn't installed). Provide q (free text) and/or name (song).
  crateSearch: (opts: {
    q?: string
    name?: string
    k?: number
    camelot?: string
    bpmMin?: number
    bpmMax?: number
  }) => {
    const p = new URLSearchParams()
    if (opts.q) p.set('q', opts.q)
    if (opts.name) p.set('name', opts.name)
    if (opts.k) p.set('k', String(opts.k))
    if (opts.camelot) p.set('camelot', opts.camelot)
    if (opts.bpmMin != null) p.set('bpm_min', String(opts.bpmMin))
    if (opts.bpmMax != null) p.set('bpm_max', String(opts.bpmMax))
    return get<{ results: CrateSearchResult[]; backend: string }>(
      `/library/crate-search?${p.toString()}`,
    )
  },
  // Build / update the CLAP embedding index (queued job).
  buildClapIndex: (force = false) =>
    post<{ job_id: string }>(`/library/build-clap-index?force=${force}`, {}),
  // Compute per-stem-type LUFS corpus targets (queued job). Run once after
  // library setup so remixes use corpus-derived loudness targets.
  calibrateLufs: () =>
    post<{ job_id: string }>('/library/calibrate-lufs', {}),
  // Batch-analyzes every library song that's missing BPM/key/energy data —
  // backs the "Analyze missing" button on Library Atlas. No payload needed;
  // the backend scans has_analysis() across the whole library itself.
  // force=true re-analyzes the whole library (refreshes stale cached
  // BPM/key values from before analysis-algorithm fixes).
  analyzeMissing: (force = false) =>
    post<{ job_id: string }>(`/library/analyze-missing${force ? '?force=true' : ''}`, {}),
}

// --- Remix ---

export const remixApi = {
  create:  (req: DJRemixRequest) =>
    post<{ job_id: string }>('/dj-remix', req),
  preview: (req: DJPreviewRequest) =>
    post<{ job_id: string }>('/dj-remix/preview', req),
  chain:   (songs: string[], opts?: Record<string, unknown>) =>
    post<{ job_id: string }>('/dj-chain', { songs, ...opts }),
  // 👍/👎 on a rendered mix/preview — trains the spectral cue-matching weights
  feedback: (sessionId: string, liked: boolean) =>
    post<{ updated: boolean; n_updates?: number }>('/dj-remix/feedback', {
      session_id: sessionId,
      liked,
    }),
}

// --- Jobs ---

export interface JobListFilters {
  limit?: number
  /** Backend enum value, e.g. 'dj_remix'. Filtered server-side, before the limit. */
  jobType?: string
  /** Backend enum value, e.g. 'done' (not the uppercase frontend 'COMPLETED'). */
  status?: string
}

export const jobsApi = {
  // Filters are applied server-side on purpose: /jobs returns the newest `limit`
  // jobs, so filtering client-side hides every match that falls outside that
  // window — which is what made Mix Vault look empty against a full job store.
  list: (filters: JobListFilters = {}) => {
    const qs = new URLSearchParams()
    if (filters.limit   !== undefined) qs.set('limit', String(filters.limit))
    if (filters.jobType !== undefined) qs.set('job_type', filters.jobType)
    if (filters.status  !== undefined) qs.set('status', filters.status)
    const suffix = qs.toString() ? `?${qs}` : ''
    return get<RawJob[]>(`/jobs${suffix}`).then((js) => js.map(normalizeJob))
  },
  cancel: (id: string) => del<void>(`/jobs/${id}`),
}

// --- Crates ---

export const cratesApi = {
  // Backend GET /crates returns { crates: [...] } — an object, not a bare
  // array (same shape mismatch class as the favoritesApi.list bug noted in
  // DEVELOPING.md). Unwrapping here is what actually crashed Library Atlas:
  // allCrates.map() inside CratesSection on an object with no .map().
  list:    ()                           => get<{ crates: Crate[] }>('/crates').then((r) => r.crates ?? []),
  create:  (name: string)               => post<Crate>('/crates', { name }),
  delete:  (id: string)                 => del<void>(`/crates/${id}`),
  songs:   (id: string)                 =>
    get<{ songs: string[] }>(`/crates/${id}/songs`).then((r) => r.songs ?? []),
  // Backend POST /crates/{id}/songs reads `song_name`, not `name` — sending
  // `name` made every add-to-crate from Library Atlas 400 with
  // "'song_name' is required". Same shape-mismatch class as favoritesApi.list.
  addSong: (id: string, name: string)   => post<void>(`/crates/${id}/songs`, { song_name: name }),
  removeSong: (id: string, name: string) =>
    del<void>(`/crates/${id}/songs/${encodeURIComponent(name)}`),
  // PATCH /crates/{id} exists on the backend (routers/crates.py rename_crate) and
  // src/__tests__/api-contract.test.ts pins its wire shape, so it stays.
  rename:  (id: string, name: string)   => patch<Crate>(`/crates/${id}`, { name }),
}

// --- Favorites ---

export const favoritesApi = {
  list:   () => get<{ songs: string[]; count: number }>('/favorites').then((r) => r.songs ?? []),
  add:    (name: string) => post<void>(`/favorites/${encodeURIComponent(name)}`),
  remove: (name: string) => del<void>(`/favorites/${encodeURIComponent(name)}`),
}

// --- Setlist ---

export const setlistApi = {
  optimize: (
    songs: Array<{ name: string; bpm?: number; energy?: number; camelot?: string }>,
  ) =>
    post<{ setlist: Array<{ name: string }> }>('/setlist/optimize', {
      tracks: songs.map((s) => ({
        title: s.name,
        artist: '',
        bpm: s.bpm ?? null,
        energy: s.energy ?? 0.5,
        camelot: s.camelot ?? null,
      })),
    }).then((r) => r.setlist.map((t) => t.name)),
}

// --- Feedback telemetry (SELF_IMPROVING_DJ_RESEARCH.md §3, Stage A) ---
// Instrumentation only — this collects the event stream Stage B will later
// analyze to decide whether a learned preference correction (Stage C) is
// even worth building. Nothing here scores or ranks anything.

export const feedbackApi = {
  // Fire-and-forget: callers should NOT await this on the playback/UI hot
  // path — chain .catch(() => {}) at the call site (mirrors the backend's
  // own "log and swallow" posture on a broken feedback pipe) so a network
  // hiccup can never stall or interrupt what the user is actually doing.
  logEvent: (opts: {
    eventType: FeedbackEventType
    songA: string
    songB?: string
    jobId?: string
    positionSec?: number
    context?: Record<string, unknown>
  }) =>
    post<{ event_id: string; logged: boolean }>('/feedback/event', {
      event_type: opts.eventType,
      song_a: opts.songA,
      song_b: opts.songB,
      job_id: opts.jobId,
      position_sec: opts.positionSec,
      context: opts.context,
    }),
}

// --- AI / Generative ---

/** GET /ai/models body (scripts/api/schemas.py ModelStatusResponse). */
export const aiApi = {
  // Backend StyleTransferRequest requires song_name + description (free-text
  // MusicGen style prompt) — NOT a second track name. See schemas.py.
  styleTransfer: (songName: string, description: string, opts?: Record<string, unknown>) =>
    post<{ job_id: string }>('/ai/style-transfer', { song_name: songName, description, ...opts }),
  // Backend InpaintRequest requires song_a (outgoing) + song_b (incoming).
  inpaint: (songA: string, songB: string, opts?: Record<string, unknown>) =>
    post<{ job_id: string }>('/ai/inpaint', { song_a: songA, song_b: songB, ...opts }),
  // Separate endpoint — was previously (incorrectly) faked via inpaint(tokenize:true).
  tokenize: (songName: string, opts?: Record<string, unknown>) =>
    post<{ job_id: string }>('/ai/tokenize', { song_name: songName, ...opts }),
}
