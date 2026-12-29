/* ============================================================
   AI RemixMate — Right Inspector Panel
   Live job queue, activity log, and system health.
   Updates in real-time from Zustand (fed by SSE).
   ============================================================ */

import { useState } from 'react'
import { X, Activity, ListOrdered, Cpu, RotateCcw, ThumbsUp, ThumbsDown } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { useShallow } from 'zustand/react/shallow'
import { useAppStore, selectRecentJobs, type ActivityEntry } from '@/stores/appStore'
import { useJobTimer } from '@/hooks/useJobTimer'
import { useToast } from '@/components/toastContext'
import { remixApi, feedbackApi, jobsApi, errorText } from '@/lib/api'
import type { Job, DJRemixRequest, DJPreviewRequest } from '@/types'
import './RightInspector.css'

// Where clicking a job card should take you, based on job.type. Substring
// match rather than exact — backend job types aren't a single closed enum
// (style_transfer/inpaint/tokenize/index_rebuild jobs are tagged loosely),
// so this stays correct even if a new job type is added later.
function jobDestination(type: string): string {
  const t = type.toLowerCase()
  if (t.includes('remix') || t.includes('chain'))               return '/mix-vault'
  if (t.includes('download') || t.includes('playlist'))         return '/operations'
  if (t.includes('stem'))                                        return '/library-atlas'
  if (t.includes('style') || t.includes('inpaint') || t.includes('tokeniz')) return '/ai-lab'
  if (t.includes('analy') || t.includes('index') || t.includes('clap'))     return '/library-atlas'
  return '/library-atlas'
}

// --- Job card ---

function jobStatusClass(status: Job['status']): string {
  switch (status) {
    case 'RUNNING':   return 'badge--running'
    case 'COMPLETED': return 'badge--success'
    case 'FAILED':    return 'badge--error'
    case 'CANCELLED': return 'badge--pending'
    case 'PENDING':   return 'badge--pending'
    default:          return 'badge--pending'
  }
}

function formatDuration(createdAt: string, updatedAt: string): string {
  const ms = new Date(updatedAt).getTime() - new Date(createdAt).getTime()
  if (ms < 0) return '—'
  const s = Math.round(ms / 1000)
  if (s < 60) return `${s}s`
  const m = Math.floor(s / 60)
  return `${m}m ${s % 60}s`
}

function RunningTimer({ job }: { job: Job }) {
  const { elapsed, eta } = useJobTimer(job)
  return (
    <span className="text-muted font-mono inspector-job-card__timer" style={{ fontSize: 'var(--text-xs)' }}>
      ⏱ {elapsed}s elapsed{eta !== null ? ` · ~${eta}s left` : ''}
    </span>
  )
}

// Song-pair context for feedback telemetry (SELF_IMPROVING_DJ_RESEARCH.md
// §3) — chain jobs carry songs[] instead of song_a/song_b; first/last is
// an approximation, same tradeoff MixVault.tsx makes for the same reason.
function feedbackSongPair(job: Job): { songA?: string; songB?: string } {
  const meta = (job.meta as { song_a?: string; song_b?: string; songs?: string[] }) ?? {}
  const songA = meta.song_a ?? meta.songs?.[0]
  const songB = meta.song_b ?? (meta.songs && meta.songs.length > 1 ? meta.songs[meta.songs.length - 1] : undefined)
  return { songA, songB }
}

function JobCard({ job }: { job: Job }) {
  const removeJob = useAppStore((s) => s.removeJob)
  const { push } = useToast()
  const navigate = useNavigate()

  // The card goes only once the backend confirms; a failed DELETE leaves the
  // job (still running server side) on screen and says so in the activity log.
  async function handleCancel() {
    try {
      await jobsApi.cancel(job.job_id)
      removeJob(job.job_id)
    } catch (err) {
      useAppStore.getState().pushActivity({
        level: 'error', job_id: job.job_id,
        message: `Cancel failed for ${job.type}: ${errorText(err)}`,
      })
    }
  }
  const [feedbackSent, setFeedbackSent] = useState<'up' | 'down' | null>(null)

  function handleThumbs(direction: 'up' | 'down') {
    if (feedbackSent) return   // one verdict per render, same convention as
                               // the existing spectral-matching feedback buttons
    const { songA, songB } = feedbackSongPair(job)
    if (!songA) return
    setFeedbackSent(direction)
    feedbackApi
      .logEvent({
        eventType: direction === 'up' ? 'thumbs_up' : 'thumbs_down',
        songA, songB, jobId: job.job_id,
      })
      .catch(() => setFeedbackSent(null))   // let the user retry if the request actually failed
  }

  function handleCardClick(e: React.MouseEvent) {
    // Don't hijack clicks on the cancel/retry buttons inside the card.
    if ((e.target as HTMLElement).closest('button')) return
    const dest = jobDestination(job.type)
    if (job.status === 'RUNNING' || job.status === 'PENDING') {
      // Navigating away doesn't stop the job (it keeps running server-side),
      // but it does drop this live progress view and the in-flight upload
      // state some pages hold (e.g. a bridge-beat file picked on Mix Deck).
      // Warn before doing that instead of silently yanking the user off an
      // in-progress screen.
      const ok = window.confirm(
        `This ${job.type} job is still running. Redirecting now won't stop ` +
        `it, but you'll lose this live progress view — it might break ` +
        `whatever you were doing on this page. Redirect anyway?`,
      )
      if (!ok) return
    }
    navigate(dest)
  }

  async function handleRetry() {
    const meta = (job.meta as Record<string, unknown>) ?? {}
    const upsertJob = useAppStore.getState().upsertJob
    try {
      let res: { job_id: string }
      const request = meta.request as Record<string, unknown> | undefined
      // Replay the request the route stored at create time, verbatim; the
      // song only branches below cover jobs created before meta.request.
      // The backend tags chains as dj_remix too, so route on the request shape.
      if (request && Array.isArray(request.songs)) {
        const { songs, ...opts } = request
        res = await remixApi.chain(songs as string[], opts)
      } else if (request) {
        res = meta.preview
          ? await remixApi.preview(request as unknown as DJPreviewRequest)
          : await remixApi.create(request as unknown as DJRemixRequest)
      } else if (job.type === 'dj_remix' && meta.song_a && meta.song_b) {
        res = await remixApi.create({ song_a: meta.song_a as string, song_b: meta.song_b as string })
      } else if (Array.isArray(meta.songs)) {
        res = await remixApi.chain(meta.songs as string[])
      } else {
        throw new Error('the job does not say which songs it used')
      }
      upsertJob({
        job_id: res.job_id, status: 'PENDING', type: job.type,
        progress: 0, message: 'Retrying…',
        created_at: new Date().toISOString(), updated_at: new Date().toISOString(),
      })
    } catch (err) {
      useAppStore.getState().pushActivity({
        level: 'error', job_id: job.job_id, message: `Retry failed for ${job.type}: ${errorText(err)}`,
      })
      push({ level: 'error', message: `Retry failed: ${errorText(err)}` })
    }
  }

  return (
    <div
      className={`inspector-job-card inspector-job-card--clickable ${job.status === 'RUNNING' ? 'inspector-job-card--running' : ''}`}
      onClick={handleCardClick}
      role="button"
      tabIndex={0}
      title={`Go to ${jobDestination(job.type).replace('/', '').replace('-', ' ')}`}
      onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') handleCardClick(e as unknown as React.MouseEvent) }}
    >
      <div className="inspector-job-card__header">
        <span className="inspector-job-card__type font-mono">{job.type}</span>
        <span className={`badge ${jobStatusClass(job.status)}`}>
          {job.status === 'RUNNING' && (
            <span className="pulse-dot pulse-dot--amber" style={{ marginRight: 4 }} />
          )}
          {job.status}
        </span>
      </div>

      {job.status === 'RUNNING' && (
        <div className="inspector-job-card__progress-bar">
          <div
            className="inspector-job-card__progress-fill"
            style={{ width: `${job.progress}%` }}
          />
        </div>
      )}

      <div className="inspector-job-card__meta">
        <span className="text-muted font-mono" style={{ fontSize: 'var(--text-xs)' }}>
          {job.message || '—'}
        </span>
        {job.status === 'RUNNING' && <RunningTimer job={job} />}
        {job.status !== 'PENDING' && job.status !== 'RUNNING' && (
          <span className="text-muted font-mono" style={{ fontSize: 'var(--text-xs)' }}>
            {formatDuration(job.created_at, job.updated_at)}
          </span>
        )}
      </div>

      {(job.status === 'PENDING' || job.status === 'RUNNING') && (
        <button
          className="inspector-job-card__cancel"
          onClick={handleCancel}
          title="Cancel job"
          aria-label="Cancel job"
        >
          <X size={10} />
        </button>
      )}

      {job.status === 'FAILED' && job.type === 'dj_remix' && (
        <button className="inspector-job-card__retry" onClick={handleRetry}>
          ↺ Retry
        </button>
      )}

      {job.status === 'COMPLETED' && job.type === 'dj_remix' && (
        <div className="inspector-job-card__feedback">
          <button
            className={`inspector-job-card__thumb ${feedbackSent === 'up' ? 'inspector-job-card__thumb--active' : ''}`}
            onClick={() => handleThumbs('up')}
            disabled={feedbackSent !== null}
            title="This transition worked"
            aria-label="Thumbs up"
          >
            <ThumbsUp size={11} />
          </button>
          <button
            className={`inspector-job-card__thumb ${feedbackSent === 'down' ? 'inspector-job-card__thumb--active' : ''}`}
            onClick={() => handleThumbs('down')}
            disabled={feedbackSent !== null}
            title="This transition didn't work"
            aria-label="Thumbs down"
          >
            <ThumbsDown size={11} />
          </button>
        </div>
      )}
    </div>
  )
}

// --- Activity entry row ---

function ActivityRow({ entry }: { entry: ActivityEntry }) {
  const levelColor = {
    info:    'var(--color-text-secondary)',
    success: 'var(--color-green-500)',
    warn:    'var(--color-amber-500)',
    error:   'var(--color-crimson-500)',
  }[entry.level]

  const time = new Date(entry.ts).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })

  return (
    <div className="activity-row">
      <span className="activity-row__dot" style={{ backgroundColor: levelColor }} />
      <div className="activity-row__body">
        <span className="activity-row__message">{entry.message}</span>
        <span className="activity-row__time font-mono">{time}</span>
      </div>
    </div>
  )
}

// --- System tab ---

function SystemTab() {
  const { apiHealth, sseConnected, uptimeSeconds, machineProfile } = useAppStore(
    useShallow((s) => ({
      apiHealth:      s.apiHealth,
      sseConnected:   s.sseConnected,
      uptimeSeconds:  s.uptimeSeconds,
      machineProfile: s.machineProfile,
    })),
  )

  function formatUptime(s: number): string {
    const h = Math.floor(s / 3600)
    const m = Math.floor((s % 3600) / 60)
    const sec = s % 60
    return h > 0 ? `${h}h ${m}m` : m > 0 ? `${m}m ${sec}s` : `${sec}s`
  }

  return (
    <div className="inspector-system">
      <div className="inspector-system__row">
        <span className="text-muted">API</span>
        <span className={`badge ${apiHealth === 'ok' ? 'badge--success' : apiHealth === 'degraded' ? 'badge--running' : 'badge--error'}`}>
          {apiHealth}
        </span>
      </div>
      <div className="inspector-system__row">
        <span className="text-muted">Live stream</span>
        <span className={`badge ${sseConnected ? 'badge--success' : 'badge--error'}`}>
          {sseConnected ? 'connected' : 'off'}
        </span>
      </div>
      {uptimeSeconds > 0 && (
        <div className="inspector-system__row">
          <span className="text-muted">Uptime</span>
          <span className="font-mono text-secondary" style={{ fontSize: 'var(--text-sm)' }}>
            {formatUptime(uptimeSeconds)}
          </span>
        </div>
      )}
      {machineProfile && (
        <>
          <div className="inspector-system__divider" />
          <div className="inspector-system__row">
            <span className="text-muted">Host</span>
            <span className="font-mono text-secondary" style={{ fontSize: 'var(--text-xs)', maxWidth: '160px', overflow: 'hidden', textOverflow: 'ellipsis' }}>
              {machineProfile.hostname}
            </span>
          </div>
          <div className="inspector-system__row">
            <span className="text-muted">GPU</span>
            <span className={`badge ${machineProfile.gpu_backend === 'cpu' ? 'badge--pending' : 'badge--ice'}`}>
              {machineProfile.gpu_backend.toUpperCase()}
              {machineProfile.gpu_name ? ` · ${machineProfile.gpu_name}` : ''}
            </span>
          </div>
          <div className="inspector-system__row">
            <span className="text-muted">Tier</span>
            <span className={`badge ${machineProfile.tier === 'pro' ? 'badge--ice' : machineProfile.tier === 'high' ? 'badge--success' : 'badge--pending'}`}>
              {machineProfile.tier.toUpperCase()}
            </span>
          </div>
        </>
      )}
    </div>
  )
}

// --- Main component ---

export function RightInspector() {
  const {
    inspectorTab, setInspectorTab, toggleInspector,
    activityLog, clearActivity, clearJobs, restartSession,
  } = useAppStore(
      useShallow((s) => ({
        inspectorTab:    s.inspectorTab,
        setInspectorTab: s.setInspectorTab,
        toggleInspector: s.toggleInspector,
        activityLog:     s.activityLog,
        clearActivity:   s.clearActivity,
        clearJobs:       s.clearJobs,
        restartSession:  s.restartSession,
      })),
    )

  const recentJobs = useAppStore(useShallow(selectRecentJobs))
  const activeJobCount = recentJobs.filter(
    (j) => j.status === 'RUNNING' || j.status === 'PENDING',
  ).length
  const hasDismissableJobs = recentJobs.some(
    (j) => j.status !== 'RUNNING' && j.status !== 'PENDING',
  )

  return (
    <aside className="right-inspector">
      {/* Header */}
      <div className="right-inspector__header">
        <span className="right-inspector__title font-display">Inspector</span>
        <button
          className="right-inspector__close"
          onClick={toggleInspector}
          title="Close inspector"
          aria-label="Close inspector"
        >
          <X size={14} />
        </button>
      </div>

      {/* Tabs */}
      <div className="right-inspector__tabs" role="tablist">
        <button
          className={`inspector-tab ${inspectorTab === 'jobs' ? 'inspector-tab--active' : ''}`}
          onClick={() => setInspectorTab('jobs')}
          role="tab"
          aria-selected={inspectorTab === 'jobs'}
        >
          <ListOrdered size={12} />
          Jobs
          {activeJobCount > 0 && (
            <span className="inspector-tab__badge">{activeJobCount}</span>
          )}
        </button>
        <button
          className={`inspector-tab ${inspectorTab === 'activity' ? 'inspector-tab--active' : ''}`}
          onClick={() => setInspectorTab('activity')}
          role="tab"
          aria-selected={inspectorTab === 'activity'}
        >
          <Activity size={12} />
          Activity
        </button>
        <button
          className={`inspector-tab ${inspectorTab === 'system' ? 'inspector-tab--active' : ''}`}
          onClick={() => setInspectorTab('system')}
          role="tab"
          aria-selected={inspectorTab === 'system'}
        >
          <Cpu size={12} />
          System
        </button>
      </div>

      {/* Tab content */}
      <div className="right-inspector__content scroll-y">
        {inspectorTab === 'jobs' && (
          <div className="inspector-jobs">
            {(hasDismissableJobs) && (
              <div className="inspector-jobs__toolbar">
                <button
                  className="inspector-activity__clear"
                  onClick={clearJobs}
                  title="Dismiss finished job cards (keeps anything still running)"
                >
                  Clear
                </button>
                <button
                  className="inspector-activity__clear"
                  onClick={restartSession}
                  title="Start a fresh session — hides stale jobs from before now (use after restarting the backend)"
                >
                  <RotateCcw size={10} style={{ marginRight: 3, verticalAlign: '-1px' }} />
                  Restart session
                </button>
              </div>
            )}
            {recentJobs.length === 0 ? (
              <div className="inspector-empty">
                <span className="text-muted">No recent jobs</span>
              </div>
            ) : (
              recentJobs.map((job) => <JobCard key={job.job_id} job={job} />)
            )}
          </div>
        )}

        {inspectorTab === 'activity' && (
          <div className="inspector-activity">
            {activityLog.length > 0 && (
              <button
                className="inspector-activity__clear text-muted"
                onClick={clearActivity}
              >
                Clear
              </button>
            )}
            {activityLog.length === 0 ? (
              <div className="inspector-empty">
                <span className="text-muted">No activity yet</span>
              </div>
            ) : (
              activityLog.map((entry) => <ActivityRow key={entry.id} entry={entry} />)
            )}
          </div>
        )}

        {inspectorTab === 'system' && <SystemTab />}
      </div>
    </aside>
  )
}
