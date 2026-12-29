/* ============================================================
   AI RemixMate — Global Zustand store
   Lightweight client-side state: jobs, health, SSE.
   Server state (library data, etc.) lives in React Query cache.
   ============================================================ */

import { create } from 'zustand'
import type { Job, HealthStatus, MachineProfile } from '@/types'

interface AppState {
  // --- Health / connection ---
  apiHealth: 'unknown' | 'ok' | 'degraded' | 'down'
  sseConnected: boolean
  uptimeSeconds: number
  machineProfile: MachineProfile | null
  setApiHealth: (h: HealthStatus['status'] | 'unknown') => void
  setSseConnected: (v: boolean) => void
  setUptimeSeconds: (v: number) => void
  setMachineProfile: (p: MachineProfile) => void

  // --- Live jobs (from SSE or polling) ---
  jobs: Record<string, Job>    // keyed by job_id
  upsertJob: (job: Job) => void
  removeJob: (id: string) => void
  // Add or refresh by id. /jobs returns only the newest page, so replacing the
  // map would drop every job that fell outside it.
  mergeJobs: (jobs: Job[]) => void

  // --- Session boundary — resets on every page load. Terminal-status jobs
  // (COMPLETED/FAILED/CANCELLED) created before this timestamp are hidden
  // from the Jobs tab by default, so a backend restart's pile of stale
  // "process restarted" failures doesn't clutter every future session.
  sessionStartedAt: number
  clearJobs: () => void
  restartSession: () => void

  // --- Completion log (timestamps of COMPLETED jobs, last 60 min) ---
  completionLog: number[]

  // --- Activity log (recent SSE events, human-readable) ---
  activityLog: ActivityEntry[]
  pushActivity: (entry: Omit<ActivityEntry, 'id' | 'ts'>) => void
  clearActivity: () => void

  // --- Inspector panel ---
  inspectorTab: 'jobs' | 'activity' | 'system'
  setInspectorTab: (tab: AppState['inspectorTab']) => void

  // --- Right inspector collapse state ---
  inspectorOpen: boolean
  toggleInspector: () => void
}

export interface ActivityEntry {
  id: string
  ts: string
  level: 'info' | 'success' | 'warn' | 'error'
  message: string
  job_id?: string
}

/** Did this job finish while the person was here? False for a job that a page
 *  load finds already finished: created before this session and never seen running. */
export function finishedNow(
  s: Pick<AppState, 'sessionStartedAt'>, seen: Job['status'] | undefined, job: Job,
): boolean {
  if (seen === job.status) return false
  return seen !== undefined || new Date(job.created_at).getTime() >= s.sessionStartedAt
}

let _activitySeq = 0

export const useAppStore = create<AppState>((set) => ({
  // Health
  apiHealth: 'unknown',
  sseConnected: false,
  uptimeSeconds: 0,
  machineProfile: null,
  setApiHealth: (h) => set({ apiHealth: h }),
  setSseConnected: (v) => set({ sseConnected: v }),
  setUptimeSeconds: (v) => set({ uptimeSeconds: v }),
  setMachineProfile: (p) => set({ machineProfile: p }),

  // Jobs
  jobs: {},
  completionLog: [],
  upsertJob: (job) =>
    set((s) => {
      const prev = s.jobs[job.job_id]
      const justCompleted = job.status === 'COMPLETED' && finishedNow(s, prev?.status, job)
      if (justCompleted) {
        const cutoff = Date.now() - 60 * 60 * 1000
        return {
          jobs: { ...s.jobs, [job.job_id]: job },
          completionLog: [...s.completionLog.filter((t) => t > cutoff), Date.now()],
        }
      }
      return { jobs: { ...s.jobs, [job.job_id]: job } }
    }),
  removeJob: (id) =>
    set((s) => {
      const next = { ...s.jobs }
      delete next[id]
      return { jobs: next }
    }),
  mergeJobs: (jobs) =>
    set((s) => ({
      jobs: { ...s.jobs, ...Object.fromEntries(jobs.map((j) => [j.job_id, j])) },
    })),

  sessionStartedAt: Date.now(),
  clearJobs: () =>
    set((s) => {
      const next: Record<string, Job> = {}
      for (const [id, job] of Object.entries(s.jobs)) {
        if (job.status === 'RUNNING' || job.status === 'PENDING') next[id] = job
      }
      return { jobs: next }
    }),
  restartSession: () => {
    const now = Date.now()
    set((s) => {
      const next: Record<string, Job> = {}
      for (const [id, job] of Object.entries(s.jobs)) {
        if (job.status === 'RUNNING' || job.status === 'PENDING') next[id] = job
      }
      return { jobs: next, sessionStartedAt: now }
    })
    const id = `act_${++_activitySeq}`
    const entry: ActivityEntry = {
      id, ts: new Date().toISOString(), level: 'info',
      message: 'Session restarted — showing jobs from now on',
    }
    set((s) => ({
      activityLog: [entry, ...s.activityLog].slice(0, 200),
    }))
  },

  // Activity
  activityLog: [],
  pushActivity: (entry) => {
    const id = `act_${++_activitySeq}`
    const ts = new Date().toISOString()
    const full: ActivityEntry = { id, ts, ...entry }
    set((s) => ({
      activityLog: [full, ...s.activityLog].slice(0, 200),   // keep latest 200
    }))
  },
  clearActivity: () => set({ activityLog: [] }),

  // Inspector
  inspectorTab: 'jobs',
  setInspectorTab: (tab) => set({ inspectorTab: tab }),
  inspectorOpen: true,
  toggleInspector: () => set((s) => ({ inspectorOpen: !s.inspectorOpen })),
}))

// --- Selectors (convenience) ---

export const selectActiveJobs = (s: AppState) =>
  Object.values(s.jobs).filter((j) => j.status === 'RUNNING' || j.status === 'PENDING')

export const selectRecentJobs = (s: AppState) =>
  Object.values(s.jobs)
    .filter((j) => {
      // Always show live work regardless of session boundary.
      if (j.status === 'RUNNING' || j.status === 'PENDING') return true
      // Hide terminal jobs that predate this session (e.g. backend-restart
      // "process restarted" failures from a previous run of the app).
      return new Date(j.created_at).getTime() >= s.sessionStartedAt
    })
    .sort((a, b) => (b.updated_at > a.updated_at ? 1 : -1))
    .slice(0, 20)
