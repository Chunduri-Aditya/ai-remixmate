/* ============================================================
   AI RemixMate — Mix Deck
   Dual-deck DJ UI: BPM/key display, compatibility score,
   transition preview → full remix job.
   ============================================================ */
import { useState, useMemo, useEffect } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Sliders,
  Music2,
  Zap,
  Play,
  GitMerge,
  RefreshCw,
  CheckCircle2,
  AlertTriangle,
  Clock,
  Loader2,
} from 'lucide-react'
import { libraryApi, analysisApi, remixApi, audioApi, errorText } from '@/lib/api'
import { useAppStore } from '@/stores/appStore'
import { usePlayerStore } from '@/stores/playerStore'
import { WaveformDeck } from '@/components/WaveformDeck'
import { TransitionTimeline, type TransitionCues } from '@/components/TransitionTimeline'
import { RemixControls } from '@/components/RemixControls'
import { type RemixOptions, REMIX_DEFAULTS } from '@/components/remixOptions'
import { CamelotWheel } from '@/components/CamelotWheel'
import type { Job, SongInfo, CompatibilityResult, SimilarTrack } from '@/types'
import './PageBase.css'
import './MixDeck.css'

const DECK_HEX: Record<'A' | 'B', string> = {
  A: '#f59e0b',  // amber-500
  B: '#38bdf8',  // ice-400
}

function DeckCard({
  label,
  song,
  songInfo,
  songs,
  suggestedSongs,
  onChange,
  audioUrl,
  cueStart,
  cueEnd,
  shortcutTarget,
  loadingSongInfo,
}: {
  label: 'A' | 'B'
  song: string
  songInfo?: SongInfo
  songs: string[]
  suggestedSongs?: string[]
  onChange: (v: string) => void
  audioUrl?: string
  cueStart?: number
  cueEnd?: number
  shortcutTarget?: boolean
  loadingSongInfo?: boolean
}) {
  const accentVar = label === 'A' ? 'var(--color-amber-500)' : 'var(--color-ice-400)'
  const glowVar   = label === 'A' ? 'var(--color-amber-glow)' : 'var(--color-ice-glow)'
  const hexColor  = DECK_HEX[label]

  return (
    <div
      className="md-deck"
      style={{ '--deck-color': accentVar, '--deck-glow': glowVar } as React.CSSProperties}
    >
      <div className="md-deck__label font-display">
        Deck {label}
      </div>

      <div className="md-select-wrap">
        <Music2 size={13} className="md-select-icon" />
        <select
          className="md-select"
          value={song}
          onChange={(e) => onChange(e.target.value)}
        >
          <option value="">— select a track —</option>
          {suggestedSongs && suggestedSongs.length > 0 ? (
            <>
              <optgroup label="✦ Similar to Deck A">
                {suggestedSongs.map((n) => (
                  <option key={`sug-${n}`} value={n}>{n}</option>
                ))}
              </optgroup>
              <optgroup label="All tracks">
                {songs.filter((n) => !suggestedSongs.includes(n)).map((n) => (
                  <option key={n} value={n}>{n}</option>
                ))}
              </optgroup>
            </>
          ) : (
            songs.map((n) => <option key={n} value={n}>{n}</option>)
          )}
        </select>
      </div>

      {song ? (
        <div className="md-deck__meta">
          <div className="md-meta-row">
            <span className="md-meta-key text-muted">BPM</span>
            <span className="md-meta-val font-mono">
              {loadingSongInfo && !songInfo?.bpm
                ? <Loader2 size={11} className="md-spin" />
                : songInfo?.bpm?.toFixed(1) ?? '—'}
            </span>
          </div>
          <div className="md-meta-row">
            <span className="md-meta-key text-muted">Key</span>
            <span className="md-meta-val font-mono">
              {loadingSongInfo && !songInfo?.key
                ? <Loader2 size={11} className="md-spin" />
                : (
                  <>
                    {songInfo?.key ?? '—'}
                    {songInfo?.camelot && (
                      <span className="md-camelot">{songInfo.camelot}</span>
                    )}
                  </>
                )}
            </span>
          </div>
          <div className="md-meta-row">
            <span className="md-meta-key text-muted">Energy</span>
            <span className="md-meta-val font-mono">
              {loadingSongInfo && songInfo?.energy == null
                ? <Loader2 size={11} className="md-spin" />
                : songInfo?.energy != null
                  ? (
                    <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                      {Math.round(songInfo.energy * 100)}
                      <span className="md-energy-bar">
                        <span
                          className="md-energy-fill"
                          style={{ width: `${Math.round(songInfo.energy * 100)}%` }}
                        />
                      </span>
                    </span>
                  )
                  : '—'}
            </span>
          </div>
          <div className="md-meta-row">
            <span className="md-meta-key text-muted">Stems</span>
            <span className={`md-meta-val font-mono ${songInfo?.has_stems ? 'md-green' : 'md-muted'}`}>
              {songInfo?.has_stems ? 'yes' : 'no'}
            </span>
          </div>
        </div>
      ) : (
        <div className="md-deck__empty text-muted">
          No track loaded
        </div>
      )}

      {audioUrl && (
        <WaveformDeck
          src={audioUrl}
          color={hexColor}
          cueStart={cueStart}
          cueEnd={cueEnd}
          shortcutTarget={shortcutTarget}
        />
      )}
    </div>
  )
}

function CompatPanel({ result }: { result: CompatibilityResult }) {
  const pct        = Math.round(result.overall * 100)
  const keyPct     = Math.round(result.key_score * 100)
  const tempoRatio = result.bpm_a && result.bpm_b ? result.bpm_b / result.bpm_a : 1.0
  const tempoOk    = tempoRatio >= 0.9 && tempoRatio <= 1.1

  const color =
    pct >= 80 ? 'var(--color-green-500)' :
    pct >= 60 ? 'var(--color-amber-500)' :
                'var(--color-crimson-500)'

  const verdict = result.compatible
    ? 'These tracks blend well — good harmonic and tempo match.'
    : 'Significant mismatch — mix with caution or adjust tempo.'

  return (
    <div className="md-compat">
      <div className="md-compat__score" style={{ '--score-color': color } as React.CSSProperties}>
        <span className="md-compat__pct font-display">{pct}</span>
        <span className="md-compat__unit text-muted">/ 100</span>
      </div>

      <p className="md-compat__verdict">{verdict}</p>

      <div className="md-compat__rows">
        <div className="md-compat__row">
          <span className="text-muted">Harmonic (key)</span>
          <div className="md-compat__bar">
            <div
              className="md-compat__fill"
              style={{ width: `${keyPct}%`, background: 'var(--color-ice-400)' }}
            />
          </div>
          <span className="font-mono" style={{ fontSize: 'var(--text-xs)' }}>{keyPct}</span>
        </div>
        <div className="md-compat__row">
          <span className="text-muted">Tempo ratio</span>
          <span
            className="font-mono"
            style={{ fontSize: 'var(--text-xs)', color: tempoOk ? 'var(--color-green-500)' : 'var(--color-amber-500)' }}
          >
            {tempoRatio.toFixed(3)}
          </span>
        </div>
        <div className="md-compat__row">
          <span className="text-muted">Camelot</span>
          <span className="font-mono" style={{ fontSize: 'var(--text-xs)' }}>
            {result.camelot_a ?? '?'} → {result.camelot_b ?? '?'}
          </span>
        </div>
        {result.bpm_a !== undefined && result.bpm_b !== undefined && (
          <div className="md-compat__row">
            <span className="text-muted">BPM</span>
            <span className="font-mono" style={{ fontSize: 'var(--text-xs)' }}>
              {result.bpm_a.toFixed(1)} → {result.bpm_b.toFixed(1)}
            </span>
          </div>
        )}
      </div>
    </div>
  )
}

function JobStatusBadge({ jobId }: { jobId: string }) {
  const job = useAppStore((s) => s.jobs[jobId])
  if (!job) return null

  const { color, icon: Icon, spin } = (() => {
    switch (job.status) {
      case 'RUNNING':   return { color: 'var(--color-amber-500)', icon: Loader2, spin: true }
      case 'COMPLETED': return { color: 'var(--color-green-500)', icon: CheckCircle2, spin: false }
      case 'FAILED':    return { color: 'var(--color-crimson-500)', icon: AlertTriangle, spin: false }
      default:          return { color: 'var(--color-text-muted)', icon: Clock, spin: false }
    }
  })()

  return (
    <div className="md-job-badge">
      <Icon size={13} style={{ color }} className={spin ? 'md-spin' : ''} />
      <span style={{ color, fontSize: 'var(--text-xs)', fontFamily: 'var(--font-mono)' }}>
        {job.status === 'RUNNING' ? `${job.progress}% — ${job.message}` : job.status.toLowerCase()}
      </span>
      {job.status === 'COMPLETED' && job.result && (job.result as { stream_url?: string }).stream_url && (
        <a
          className="md-job-link"
          href={`${import.meta.env.VITE_API_BASE || '/api'}${(job.result as { stream_url?: string }).stream_url}`}
          target="_blank"
          rel="noopener noreferrer"
        >
          <Play size={11} /> Listen
        </a>
      )}
    </div>
  )
}

function RemixResultCard({ job }: { job: Job }) {
  const [verdict, setVerdict] = useState<'up' | 'down' | 'unavailable' | null>(null)
  const r = job.result as {
    stream_url?: string
    session_id?: string
    lufs?: number
    duration_sec?: number
    quality_passed?: boolean
    quality_notes?: string | string[]
    warnings?: string[]
    harmonic_score?: number
    tempo_ratio?: number
    spectral_match?: { score: number; entry_bar: number; original_entry_bar: number } | null
  } | undefined
  if (!r) return null
  const BASE = import.meta.env.VITE_API_BASE || '/api'
  const audioUrl = r.stream_url ? `${BASE}${r.stream_url}` : null

  async function sendVerdict(liked: boolean) {
    if (!r?.session_id || verdict) return
    setVerdict(liked ? 'up' : 'down')
    try {
      await remixApi.feedback(r.session_id, liked)
    } catch {
      // 404 = no spectral record (matching off or already rated) — keep the
      // chosen state visually but mark it inert
      setVerdict('unavailable')
    }
  }

  const failedCheck = r.quality_passed === false
  const notes = [r.quality_notes ?? []].flat().join('; ')

  return (
    <div className="md-result-card">
      <div className="md-result-card__header">
        {failedCheck
          ? <AlertTriangle size={14} style={{ color: 'var(--color-amber-500)' }} />
          : <CheckCircle2 size={14} className="md-result-card__icon" />}
        <span className="font-display">{failedCheck ? 'Mix rendered, quality check failed' : 'Mix Ready'}</span>
        {r.session_id && r.spectral_match && (
          <span className="md-result-card__feedback" title="Rate this transition — the spectral matcher learns from it">
            <button
              className={`md-fb-btn ${verdict === 'up' ? 'md-fb-btn--active' : ''}`}
              disabled={verdict !== null}
              onClick={() => sendVerdict(true)}
            >👍</button>
            <button
              className={`md-fb-btn ${verdict === 'down' ? 'md-fb-btn--active' : ''}`}
              disabled={verdict !== null}
              onClick={() => sendVerdict(false)}
            >👎</button>
          </span>
        )}
        {audioUrl && (
          <Link className="md-result-card__vault-link" to="/mix-vault">
            Open in Vault →
          </Link>
        )}
      </div>
      {failedCheck && (
        <p className="text-muted" style={{ fontSize: 'var(--text-xs)' }}>
          {notes || 'Listen before you use it.'}
        </p>
      )}
      {!!r.warnings?.length && (
        <ul className="md-result-card__warnings" aria-label="Worth knowing">
          {r.warnings.map((text) => <li key={text}>{text}</li>)}
        </ul>
      )}
      <div className="md-result-card__stats">
        {r.lufs !== undefined && (
          <><span className="text-muted">LUFS</span><span className="font-mono">{r.lufs.toFixed(1)}</span></>
        )}
        {r.duration_sec !== undefined && (
          <><span className="text-muted">Duration</span><span className="font-mono">{Math.floor(r.duration_sec / 60)}:{String(Math.floor(r.duration_sec % 60)).padStart(2, '0')}</span></>
        )}
        {r.tempo_ratio !== undefined && (
          <><span className="text-muted">Tempo ratio</span><span className="font-mono">{r.tempo_ratio.toFixed(3)}</span></>
        )}
        {r.harmonic_score !== undefined && (
          <><span className="text-muted">Key match</span><span className="font-mono">{Math.round(r.harmonic_score * 100)}%</span></>
        )}
        {r.spectral_match && (
          <><span className="text-muted">Spectral fit</span><span className="font-mono">{Math.round(r.spectral_match.score * 100)}% @ bar {r.spectral_match.entry_bar}</span></>
        )}
      </div>
      {audioUrl && (
        <audio controls src={audioUrl} className="md-result-card__player" />
      )}
      {audioUrl && (
        <button
          className="md-result-card__player-btn"
          onClick={() => usePlayerStore.getState().playUrl(audioUrl, 'DJ Mix — just rendered')}
        >
          <Play size={11} /> Play in global player (EQ)
        </button>
      )}
    </div>
  )
}

export default function MixDeck() {
  const [searchParams, setSearchParams] = useSearchParams()

  const [songA, setSongA]           = useState(searchParams.get('song_a') ?? '')
  const [songB, setSongB]           = useState(searchParams.get('song_b') ?? '')
  const [compat, setCompat]         = useState<CompatibilityResult | null>(null)
  const [compatLoading, setCompatLoading] = useState(false)
  const [compatError, setCompatError]     = useState<string | null>(null)
  const [remixOpts, setRemixOpts]       = useState<RemixOptions>(REMIX_DEFAULTS)
  const [previewJobId, setPreviewJobId] = useState<string | null>(null)
  const [remixJobId, setRemixJobId]     = useState<string | null>(null)
  const [submitting, setSubmitting]     = useState(false)

  const upsertJob  = useAppStore((s) => s.upsertJob)
  const remixJob   = useAppStore((s) => remixJobId ? s.jobs[remixJobId] : null)
  const previewJob = useAppStore((s) => previewJobId ? s.jobs[previewJobId] : null)

  // Clear URL params after consuming them (clean up the address bar).
  useEffect(() => {
    if (searchParams.get('song_a') || searchParams.get('song_b')) {
      setSearchParams({}, { replace: true })
    }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const { data: songs = [] } = useQuery<SongInfo[]>({
    queryKey: ['library-atlas'],
    queryFn: libraryApi.list,
    staleTime: 60_000,
  })

  // Fetch full detail for each selected song (includes BPM / key / energy from analysis.json)
  const { data: detailA, isLoading: loadingA } = useQuery<SongInfo>({
    queryKey: ['song-detail', songA],
    queryFn: () => libraryApi.get(songA),
    enabled: !!songA,
    staleTime: 120_000,
  })
  const { data: detailB, isLoading: loadingB } = useQuery<SongInfo>({
    queryKey: ['song-detail', songB],
    queryFn: () => libraryApi.get(songB),
    enabled: !!songB,
    staleTime: 120_000,
  })

  // Fetch similar songs for Deck B when Deck A is loaded
  const { data: similarTracksA = [] } = useQuery<SimilarTrack[]>({
    queryKey: ['similar', songA],
    queryFn: () => analysisApi.similar(songA, 8),
    enabled: !!songA,
    staleTime: 300_000,
  })

  // Strict ranked matches (full compatibility scorer, ≥85, sorted best-first).
  // 409 = Deck A not analyzed yet — treat as "no strict list available".
  const { data: strictMatches } = useQuery({
    queryKey: ['compat-matches', songA],
    queryFn: () => analysisApi.compatibilityMatches(songA, 85, 30).catch(() => null),
    enabled: !!songA,
    staleTime: 300_000,
  })

  const songNames  = useMemo(() => songs.map((s) => s.name).sort(), [songs])
  const infoA      = useMemo(() => songs.find((s) => s.name === songA), [songs, songA])
  const infoB      = useMemo(() => songs.find((s) => s.name === songB), [songs, songB])

  // Use the detailed fetch (has analysis) if available; fall back to list entry
  const songInfoA = detailA ?? infoA
  const songInfoB = detailB ?? infoB

  // Names for the "Similar to Deck A" dropdown group. Prefer the strict
  // ≥85 compatibility list (already sorted best-first); fall back to the
  // vector-similarity list when nothing clears the bar.
  const similarNamesForB = useMemo(() => {
    const strict = (strictMatches?.matches ?? []).map((m) => m.name)
    const names = strict.length > 0 ? strict : similarTracksA.map((t) => t.name)
    return names.filter((n) => n !== songA)
  }, [strictMatches, similarTracksA, songA])
  const canCompare = songA && songB && songA !== songB
  // One source of truth for the transition length: remixOpts.transition_bars.
  // The "Transition bars" picker (8/16/32) and the "Crossfade bars" slider
  // (8..64, step 8, for the lengths the picker lacks) both write it; the
  // timeline draws it and both requests send it. The API accepts 8..64.
  const transitionBars = remixOpts.transition_bars
  function setTransitionBars(raw: number) {
    const bars = Number.isFinite(raw) ? Math.min(64, Math.max(8, raw)) : REMIX_DEFAULTS.transition_bars
    setRemixOpts((prev) => ({ ...prev, transition_bars: bars }))
  }
  const shortcutDeck: 'A' | 'B' | null = songA ? 'A' : songB ? 'B' : null

  // Audio URLs for waveform display.
  const audioUrlA  = songA ? audioApi.streamUrl(songA) : undefined
  const audioUrlB  = songB ? audioApi.streamUrl(songB) : undefined

  // Where the engine put the transition, known once a preview or mix of these
  // two songs is done. Song B plays at tempo_ratio, so its span is that much longer.
  const cues = [remixJob, previewJob]
    .map((j) => (j?.status === 'COMPLETED' ? j.result : undefined) as
      (Partial<TransitionCues> & { song_a?: string; song_b?: string }) | undefined)
    .find((r) => r?.song_a === songA && r?.song_b === songB
      && r.exit_time_a !== undefined && r.entry_time_b !== undefined
      && r.transition_sec !== undefined && r.tempo_ratio !== undefined) as TransitionCues | undefined

  async function checkCompat() {
    if (!canCompare) return
    setCompatError(null)
    setCompatLoading(true)
    try {
      const res = await analysisApi.compatibility(songA, songB)
      if ('overall' in res) setCompat(res as CompatibilityResult)
    } catch (e) {
      setCompatError(errorText(e, 'Compatibility check failed'))
    } finally {
      setCompatLoading(false)
    }
  }

  async function launchPreview() {
    if (!canCompare || submitting) return
    setSubmitting(true)
    try {
      const res = await remixApi.preview({
        song_a: songA,
        song_b: songB,
        transition_bars: transitionBars,
        transition_effect: remixOpts.transition_effect,
      })
      setPreviewJobId(res.job_id)
      upsertJob({ job_id: res.job_id, status: 'PENDING', type: 'dj_remix', progress: 0, message: 'Rendering preview…', created_at: new Date().toISOString(), updated_at: new Date().toISOString(), meta: { preview: true } })
    } catch (e) {
      setCompatError(errorText(e, 'Preview failed'))
    } finally {
      setSubmitting(false)
    }
  }

  async function launchRemix() {
    if (!canCompare || submitting) return
    setSubmitting(true)
    try {
      const res = await remixApi.create({
        song_a: songA,
        song_b: songB,
        transition_bars: transitionBars,
        transition_effect: remixOpts.transition_effect,
        bridge_beat_mode: remixOpts.bridge_beat_mode,
        bridge_beat_genre: remixOpts.bridge_beat_genre,
        bridge_beat_intensity: remixOpts.bridge_beat_intensity,
      })
      setRemixJobId(res.job_id)
      upsertJob({ job_id: res.job_id, status: 'PENDING', type: 'dj_remix', progress: 0, message: 'Rendering full mix…', created_at: new Date().toISOString(), updated_at: new Date().toISOString() })
    } catch (e) {
      setCompatError(errorText(e, 'Remix failed'))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="page-base">
      <header className="page-base__header">
        <Sliders size={20} strokeWidth={1.5} className="page-base__header-icon" />
        <div>
          <h1 className="page-base__title font-display">Mix Deck</h1>
          <p className="page-base__sub text-muted">
            Harmonic matching · stem-aware crossfade · broadcast-mastered output
          </p>
        </div>
      </header>

      <div className="page-base__body md-body">
        {/* Decks row */}
        <div className="md-decks-row">
          <DeckCard
            label="A"
            song={songA}
            songInfo={songInfoA}
            songs={songNames}
            onChange={(v) => { setSongA(v); setCompat(null) }}
            audioUrl={audioUrlA}
            cueStart={cues?.exit_time_a}
            cueEnd={cues && cues.exit_time_a + cues.transition_sec}
            shortcutTarget={shortcutDeck === 'A'}
            loadingSongInfo={loadingA}
          />

          <div className="md-center">
            <GitMerge size={20} strokeWidth={1.5} style={{ color: 'var(--color-text-faint)' }} />
            <button
              className="md-compat-btn"
              disabled={!canCompare || compatLoading}
              onClick={checkCompat}
            >
              {compatLoading ? <RefreshCw size={12} className="md-spin" /> : <Zap size={12} />}
              Check compatibility
            </button>
          </div>

          <DeckCard
            label="B"
            song={songB}
            songInfo={songInfoB}
            songs={songNames}
            suggestedSongs={similarNamesForB}
            onChange={(v) => { setSongB(v); setCompat(null) }}
            audioUrl={audioUrlB}
            cueStart={cues?.entry_time_b}
            cueEnd={cues && cues.entry_time_b + cues.transition_sec * cues.tempo_ratio}
            shortcutTarget={shortcutDeck === 'B'}
            loadingSongInfo={loadingB}
          />
        </div>

        {/* Compat result + transition timeline */}
        {compatError && (
          <div className="md-error">{compatError}</div>
        )}
        {compat && <CompatPanel result={compat} />}

        {/* Strict ranked matches for Deck A (full scorer, ≥85, sorted) */}
        {songA && strictMatches && (
          <div className="md-matches">
            <div className="md-matches__head">
              <span className="md-matches__title font-display">
                Top matches for Deck A <span className="font-mono">≥{strictMatches.min_score}</span>
              </span>
              <span className="text-muted" style={{ fontSize: 'var(--text-xs)' }}>
                {strictMatches.matches.length} of {strictMatches.scored} scored
                {strictMatches.skipped_unanalyzed > 0 &&
                  ` · ${strictMatches.skipped_unanalyzed} unanalyzed skipped`}
              </span>
            </div>
            {strictMatches.matches.length === 0 ? (
              <div className="text-muted" style={{ fontSize: 'var(--text-xs)' }}>
                Nothing scores ≥{strictMatches.min_score} against this track — try another Deck A
                or analyze more of the library.
              </div>
            ) : (
              <div className="md-matches__list">
                {strictMatches.matches.map((m) => (
                  <button
                    key={m.name}
                    className={`md-match-row ${m.name === songB ? 'md-match-row--active' : ''}`}
                    onClick={() => { setSongB(m.name); setCompat(null) }}
                    title={`Load into Deck B — ${m.key_info ?? ''}`}
                  >
                    <span className="md-match-row__score font-mono">{Math.round(m.score)}</span>
                    <span className="md-match-row__name">{m.name}</span>
                    {m.camelot && <span className="md-match-row__chip">{m.camelot}</span>}
                    <span className="md-match-row__bpm font-mono">{m.bpm.toFixed(0)} bpm</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
        {songA && songB && (
          <div style={{ display: 'flex', justifyContent: 'center', paddingTop: 'var(--space-2)' }}>
            <CamelotWheel camelotA={songInfoA?.camelot} camelotB={songInfoB?.camelot} size={220} />
          </div>
        )}
        {compat && (
          <TransitionTimeline
            result={compat}
            durationA={songInfoA?.duration}
            durationB={songInfoB?.duration}
            transitionBars={transitionBars}
            cues={cues}
          />
        )}

        {/* Remix options */}
        {canCompare && (
          <RemixControls value={remixOpts} onChange={setRemixOpts} />
        )}

        {/* Transition controls */}
        {canCompare && (
          <div className="md-controls">
            <h3 className="md-controls__title">Transition Controls</h3>
            <div className="md-controls__row">
              <div className="md-control">
                <label className="md-control__label">Crossfade bars</label>
                <div className="md-slider-row">
                  <input
                    type="range"
                    min={8}
                    max={64}
                    step={8}
                    value={transitionBars}
                    onChange={(e) => setTransitionBars(parseInt(e.target.value, 10))}
                    className="md-slider"
                  />
                  <span className="md-slider-val font-mono">{transitionBars}</span>
                </div>
              </div>
            </div>

            <div className="md-action-row">
              <button
                className="md-btn md-btn--secondary"
                disabled={submitting}
                onClick={launchPreview}
              >
                {submitting ? <Loader2 size={14} className="md-spin" /> : <Play size={14} />}
                Preview transition
              </button>
              <button
                className="md-btn md-btn--primary"
                disabled={submitting}
                onClick={launchRemix}
              >
                {submitting ? <Loader2 size={14} className="md-spin" /> : <GitMerge size={14} />}
                Full remix (−14 LUFS)
              </button>
            </div>

            {previewJobId && <JobStatusBadge jobId={previewJobId} />}
            {remixJobId   && <JobStatusBadge jobId={remixJobId} />}
            {remixJob?.status === 'COMPLETED' && <RemixResultCard job={remixJob} />}
          </div>
        )}

        {!songA && !songB && (
          <div className="md-splash">
            <Sliders size={36} strokeWidth={0.75} />
            <p className="font-display" style={{ fontSize: 'var(--text-xl)' }}>
              Load two tracks to start mixing
            </p>
            <p className="text-muted" style={{ fontSize: 'var(--text-sm)' }}>
              Pick a song in each deck — the engine will lock their downbeats, match tempo, and fade stems independently.
            </p>
          </div>
        )}
      </div>
    </div>
  )
}
