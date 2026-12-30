/**
 * One test per fixed UI backlog item (ids in the names). Real pages and the
 * real API client over a stubbed `fetch`, so the assertions are on what a
 * person sees and on the request that would leave the browser.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import LibraryAtlas from '@/pages/LibraryAtlas'
import MissionControl from '@/pages/MissionControl'
import MixDeck from '@/pages/MixDeck'
import MixVault from '@/pages/MixVault'
import SetBuilder from '@/pages/SetBuilder'
import SignalSearch from '@/pages/SignalSearch'
import Widget from '@/pages/Widget'
import { ShortcutsModal } from '@/components/ShortcutsModal'
import { ToastProvider } from '@/components/Toast'
import { useJobPoller } from '@/hooks/useJobPoller'
import { useSSE } from '@/hooks/useSSE'
import { ApiError, errorText, libraryApi, requestRaw, setUnauthorizedHandler } from '@/lib/api'
import { AppShell } from '@/shell/AppShell'
import { LeftRail } from '@/shell/LeftRail'
import { RightInspector } from '@/shell/RightInspector'
import { useAppStore } from '@/stores/appStore'
import type { Job } from '@/types'

// The stubbed fetch below has no audio to decode. Keeps the options each waveform was made with.
const waveforms = vi.hoisted(() => [] as Array<{ fetchParams?: RequestInit }>)
vi.mock('wavesurfer.js', () => ({
  default: {
    create: (options: { fetchParams?: RequestInit }) => {
      waveforms.push(options)
      return { destroy: () => undefined, load: async () => undefined, on: () => undefined, setVolume: () => undefined }
    },
  },
}))

const LONG_AGO = '2020-01-01T00:00:00.000Z'
const SONGS = Array.from({ length: 9 }, (_, i) => ({
  name: `Song ${i + 1}`, path: '', has_stems: false, has_analysis: true, bpm: 120, key: 'C', camelot: '8B', duration: 200,
}))
const FEATURES = {
  auth: false, stem_split: true, generative: false, license_enforce: false, spectral_learning: true, operator: true,
}

interface Seen { method: string; path: string; body?: unknown }
let requests: Seen[] = []
let answers: Array<[RegExp, unknown, number?]> = []   // first match wins, before the defaults

const DEFAULTS: Array<[RegExp, unknown, number?]> = [
  [/^\/features/, FEATURES],
  [/^\/library\?/, { songs: SONGS, stats: { total_songs: SONGS.length } }],
  [/^\/library\/[^/?]+$/, SONGS[0]],
  [/^\/library\/similar\//, { similar: [] }],
  [/^\/compatibility\/matches\//, { min_score: 85, matches: [], scored: 0, skipped_unanalyzed: 0 }],
  [/^\/recommend\//, { recommendations: [] }],
  [/^\/crates$/, { crates: [] }],
  [/^\/favorites/, { songs: [], count: 0 }],
  [/^\/health\/live/, { status: 'ok' }],
  [/^\/dj-(remix|chain)/, { job_id: 'new-job' }],
]

function job(partial: Partial<Job> & { job_id: string }): Job {
  const now = new Date().toISOString()
  return { status: 'COMPLETED', type: 'dj_remix', progress: 100, message: '', created_at: now, updated_at: now, ...partial }
}

/** The same job as the REST routes answer it (scripts/api/schemas.py JobResponse). */
function restJob(id: string, meta: object, createdAt = LONG_AGO) {
  const at = new Date(createdAt).getTime() / 1000
  return { job_id: id, job_type: 'dj_remix', status: 'COMPLETED', progress: 1, created_at: at, finished_at: at, message: '', meta }
}

function wrap(children: ReactNode, route = '/') {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return (
    <ToastProvider>
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={[route]}>{children}</MemoryRouter>
      </QueryClientProvider>
    </ToastProvider>
  )
}
const mount = (ui: ReactNode, route?: string) => render(wrap(ui, route))
const posts = (path: RegExp) => requests.filter((r) => r.method === 'POST' && path.test(r.path))

// jsdom has no EventSource; this one hands the test the handlers.
class FakeEventSource {
  static last: FakeEventSource
  onopen: (() => void) | null = null
  onmessage: ((e: { data: string }) => void) | null = null
  onerror: (() => void) | null = null
  constructor(public url: string) { FakeEventSource.last = this }
  close() {}
  send(type: string, data: object) { this.onmessage?.({ data: JSON.stringify({ type, data, ts: '' }) }) }
}

beforeEach(() => {
  requests = []
  waveforms.length = 0
  answers = []
  useAppStore.setState({
    jobs: {}, completionLog: [], activityLog: [], sseConnected: false, apiHealth: 'unknown', uptimeSeconds: 0,
    inspectorOpen: true, inspectorTab: 'jobs', sessionStartedAt: Date.now() - 1000,
  })
  vi.stubGlobal('EventSource', FakeEventSource)
  vi.stubGlobal('fetch', async (input: string | URL, init?: RequestInit) => {
    const path = String(input).replace(/^https?:\/\/[^/]+/, '').replace(/^\/api/, '')
    requests.push({ method: init?.method ?? 'GET', path, body: init?.body ? JSON.parse(init.body as string) : undefined })
    const [, body, status = 200] = [...answers, ...DEFAULTS].find(([re]) => re.test(path)) ?? [null, []]
    return {
      ok: status < 300, status, statusText: String(status),
      json: async () => body, text: async () => (typeof body === 'string' ? body : JSON.stringify(body)),
    } as unknown as Response
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('jobs that were already finished when the page loaded', () => {
  it('UI-11: raise no toast and do not count as completions; one that finishes now does both', async () => {
    mount(<AppShell />, '/account')
    act(() => useAppStore.getState().upsertJob(job({ job_id: 'old', created_at: LONG_AGO, type: 'analyze' })))
    expect(screen.queryByText(/analyze complete/)).not.toBeInTheDocument()
    expect(useAppStore.getState().completionLog).toHaveLength(0)

    act(() => useAppStore.getState().upsertJob(job({ job_id: 'mine', created_at: LONG_AGO, status: 'RUNNING' })))
    act(() => useAppStore.getState().upsertJob(job({ job_id: 'mine', created_at: LONG_AGO })))
    expect(await screen.findByText(/dj_remix complete/)).toBeInTheDocument()
    expect(useAppStore.getState().completionLog).toHaveLength(1)
  })

  it('UI-14: Mission Control adds the newest page to the store and drops nothing', async () => {
    answers = [[/^\/jobs/, [restJob('from-rest', { song_a: 'A', song_b: 'B' })]]]
    useAppStore.setState({ jobs: { kept: job({ job_id: 'kept' }) } })
    mount(<MissionControl />)
    await waitFor(() => expect(Object.keys(useAppStore.getState().jobs).sort()).toEqual(['from-rest', 'kept']))
  })

  it('UI-10, UI-20: Mix Vault names the songs, hides previews and asks once', async () => {
    answers = [[/^\/jobs/, [
      restJob('mix', { song_a: 'Alpha', song_b: 'Beta' }),
      restJob('pre', { song_a: 'Gamma', song_b: 'Delta', preview: true }),
    ]]]
    mount(<MixVault />)
    expect(await screen.findByText(/Alpha/)).toBeInTheDocument()
    expect(screen.queryByText(/Gamma/)).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Show previews (1)' })).toBeInTheDocument()
    expect(requests.filter((r) => r.path.startsWith('/jobs')).map((r) => r.path)).toEqual([
      '/jobs?limit=100&job_type=dj_remix&status=done',
    ])
  })

  it('UI-32: a refused retry says so', async () => {
    answers = [[/^\/dj-remix/, { detail: 'Too many active jobs (4)' }, 429]]
    useAppStore.setState({ jobs: { f: job({ job_id: 'f', status: 'FAILED', meta: { song_a: 'A', song_b: 'B' } }) } })
    mount(<RightInspector />)
    fireEvent.click(screen.getByRole('button', { name: '↺ Retry' }))
    expect(await screen.findByText('Retry failed: Too many active jobs (4)')).toBeInTheDocument()
    expect(useAppStore.getState().activityLog[0].message).toContain('Too many active jobs')
  })
})

describe('shell', () => {
  it('UI-06: Escape closes the help first, then the inspector; `i` and the rail bring it back', async () => {
    mount(<AppShell />, '/account')
    fireEvent.keyDown(window, { key: '?' })
    expect(await screen.findByText('Keyboard shortcuts')).toBeInTheDocument()
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(screen.queryByText('Keyboard shortcuts')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Close inspector' })).toBeInTheDocument()

    fireEvent.keyDown(window, { key: 'Escape' })
    expect(screen.queryByRole('button', { name: 'Close inspector' })).not.toBeInTheDocument()
    fireEvent.keyDown(window, { key: 'i' })
    expect(screen.getByRole('button', { name: 'Close inspector' })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Close inspector' }))
    fireEvent.click(screen.getByRole('button', { name: 'Inspector' }))
    expect(screen.getByRole('button', { name: 'Close inspector' })).toBeInTheDocument()
  })

  it('UI-24: the help lists AI Lab only while it is on', async () => {
    mount(<ShortcutsModal onClose={() => {}} />)
    await waitFor(() => expect(requests.length).toBeGreaterThan(0))
    expect(screen.queryByText('AI Lab')).not.toBeInTheDocument()
    cleanup()
    answers = [[/^\/features/, { ...FEATURES, generative: true }]]
    mount(<ShortcutsModal onClose={() => {}} />)
    expect(await screen.findByText('AI Lab')).toBeInTheDocument()
  })

  it('UI-31: one toast area for the whole app', () => {
    const { container } = mount(<AppShell />, '/account')
    expect(container.querySelectorAll('.toast-area')).toHaveLength(1)
  })

  it('UI-19: says so when the server wants a sign in and this build has none', async () => {
    answers = [[/^\/features/, { ...FEATURES, auth: true }]]
    mount(<AppShell />, '/account')
    expect(await screen.findByRole('alert')).toHaveTextContent('VITE_SUPABASE_URL')
  })

  it('UI-18: green, amber and crimson say what is reachable', async () => {
    const dot = () => document.querySelector('.left-rail__status-dot .pulse-dot')!
    mount(<LeftRail />)
    act(() => useAppStore.setState({ apiHealth: 'ok', sseConnected: true }))
    expect(dot()).toHaveClass('pulse-dot--green')
    act(() => useAppStore.setState({ sseConnected: false }))
    expect(dot()).toHaveClass('pulse-dot--amber')
    expect(dot()).toHaveAttribute('title', expect.stringContaining('API reachable, no live stream'))

    answers = [[/^\/jobs/, 'gone', 502]]
    renderHook(() => useJobPoller(true))
    await waitFor(() => expect(dot()).toHaveClass('pulse-dot--crimson'))
  })

  it('UI-40: the widget opens in its own window', () => {
    const open = vi.spyOn(window, 'open').mockReturnValue(window)
    mount(<LeftRail />)
    fireEvent.click(screen.getByRole('button', { name: 'DJ Widget (floating)' }))
    expect(open).toHaveBeenCalledWith('/widget', 'remixmate-widget', expect.stringContaining('popup'))
  })
})

describe('event stream', () => {
  const stream = () => {
    const qc = new QueryClient()
    renderHook(() => useSSE(), {
      wrapper: ({ children }: { children: ReactNode }) => <QueryClientProvider client={qc}>{children}</QueryClientProvider>,
    })
    return qc
  }

  it('UI-05: a heartbeat without uptime leaves "unknown", not NaN', async () => {
    mount(<MissionControl />)
    stream()
    act(() => FakeEventSource.last.send('heartbeat', { active_jobs: 0, clients: 1 }))
    expect(screen.getByText(/uptime unknown/)).toBeInTheDocument()
    act(() => FakeEventSource.last.send('heartbeat', { active_jobs: 0, clients: 1, uptime_seconds: 3720 }))
    expect(screen.getByText(/uptime 1h 2m/)).toBeInTheDocument()
  })

  it('UI-34: library_changed refetches the song list, once for a burst', () => {
    vi.useFakeTimers()
    try {
      const invalidate = vi.spyOn(stream(), 'invalidateQueries')
      act(() => { for (let i = 0; i < 5; i++) FakeEventSource.last.send('library_changed', {}) })
      act(() => { vi.advanceTimersByTime(1_500) })
      expect(invalidate.mock.calls.filter(([f]) => f?.queryKey?.[0] === 'library-atlas')).toHaveLength(1)
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('Mix Deck', () => {
  async function pickSongs() {
    mount(<MixDeck />, '/mix-deck?song_a=Song%201&song_b=Song%202')
    return screen.findByRole('button', { name: /Preview transition/ })
  }

  it('UI-09, UI-33: the preview sends the chosen effect and only fields the API has', async () => {
    const button = await pickSongs()
    const effect = screen.getAllByRole('combobox').find((el) => el.querySelector('option[value="echo"]'))
    if (effect) fireEvent.change(effect, { target: { value: 'echo' } })
    else fireEvent.click(screen.getByRole('button', { name: /^echo$/i }))
    fireEvent.click(button)
    await waitFor(() => expect(posts(/^\/dj-remix\/preview/)).toHaveLength(1))
    expect(posts(/^\/dj-remix\/preview/)[0].body).toEqual({
      song_a: 'Song 1', song_b: 'Song 2', transition_bars: 16, transition_effect: 'echo',
    })
  })

  it('UI-15, UI-27: a mix that failed its check is not "Mix Ready", and the vault link is a route', async () => {
    await pickSongs()
    fireEvent.click(screen.getByRole('button', { name: /Full remix/ }))
    await waitFor(() => expect(posts(/^\/dj-remix$/)).toHaveLength(1))
    const result = { stream_url: '/outputs/dj_x/mix.wav', duration_sec: 65, song_a: 'Song 1', song_b: 'Song 2' }
    await waitFor(() => expect(useAppStore.getState().jobs['new-job']).toBeDefined())
    act(() => useAppStore.getState().upsertJob(job({
      job_id: 'new-job', result: { ...result, quality_passed: false, quality_notes: ['peak above -0.1 dBFS'] },
    })))
    expect(await screen.findByText('Mix rendered, quality check failed')).toBeInTheDocument()
    expect(screen.getByText('peak above -0.1 dBFS')).toBeInTheDocument()
    expect(screen.queryByText('Mix Ready')).not.toBeInTheDocument()
    expect(screen.getByText('1:05')).toBeInTheDocument()

    act(() => useAppStore.getState().upsertJob(job({ job_id: 'new-job', result: { ...result, quality_passed: true } })))
    expect(await screen.findByText('Mix Ready')).toBeInTheDocument()
    const before = window.location.href
    fireEvent.click(screen.getByRole('link', { name: /Open in Vault/ }))
    expect(window.location.href).toBe(before)   // MemoryRouter took it; a raw anchor would leave the app
  })

  it('lists why a pair may mix poorly, and nothing when it fits', async () => {
    await pickSongs()
    fireEvent.click(screen.getByRole('button', { name: /Full remix/ }))
    await waitFor(() => expect(useAppStore.getState().jobs['new-job']).toBeDefined())
    const show = (warnings?: string[]) => act(() => useAppStore.getState().upsertJob(
      job({ job_id: 'new-job', result: { stream_url: '/outputs/dj_x/mix.wav', quality_passed: true, warnings } })))
    show(['The keys clash.', 'The tempo of Song 2 is not steady.'])
    const list = await screen.findByRole('list', { name: 'Worth knowing' })
    expect([...list.children].map((li) => li.textContent)).toEqual(['The keys clash.', 'The tempo of Song 2 is not steady.'])
    expect(screen.getByText('Mix Ready')).toBeInTheDocument()   // a warning is not a failed check
    for (const none of [[], undefined]) {                       // undefined: a mix made before this field
      show(none)
      expect(screen.queryByRole('list', { name: 'Worth knowing' })).not.toBeInTheDocument()
    }
  })
})

describe('limits the API has', () => {
  it('a finished chain lists the pairs whose beats may fall apart, and nothing when there are none', async () => {
    mount(<SetBuilder />)
    await screen.findByText('Song 1')
    for (const i of [1, 2, 3]) fireEvent.click(screen.getByTitle(`Add "Song ${i}" to set`))
    fireEvent.click(screen.getByRole('button', { name: /Chain remix \(3 tracks\)/ }))
    await waitFor(() => expect(useAppStore.getState().jobs['new-job']).toBeDefined())
    const show = (warnings?: string[]) => act(() => useAppStore.getState().upsertJob(
      job({ job_id: 'new-job', result: { stream_url: '/outputs/chain_x/mix.wav', warnings } })))
    show(['The beats of Song 1 and Song 2 may be apart.', 'The beats of Song 2 and Song 3 may be apart.'])
    const list = await screen.findByRole('list', { name: 'Worth knowing' })
    expect([...list.children].map((li) => li.textContent)).toEqual(
      ['The beats of Song 1 and Song 2 may be apart.', 'The beats of Song 2 and Song 3 may be apart.'])
    for (const none of [[], undefined]) {
      show(none)
      expect(screen.queryByRole('list', { name: 'Worth knowing' })).not.toBeInTheDocument()
    }
  })

  it('UI-08: a set of nine cannot be sent as one chain and the page says why', async () => {
    const { container } = mount(<SetBuilder />)
    await screen.findByText('Song 9')
    for (let i = 1; i <= 8; i++) fireEvent.click(screen.getByTitle(`Add "Song ${i}" to set`))
    expect(screen.getByRole('button', { name: /Chain remix \(8 tracks\)/ })).toBeEnabled()
    fireEvent.click(screen.getByTitle('Add "Song 9" to set'))
    expect(screen.getByRole('button', { name: /Chain remix \(9 tracks\)/ })).toBeDisabled()
    expect(container.querySelector('.sb-error')).toHaveTextContent('at most 8 tracks')
  })

  it('UI-17: By track stops at 20; going back from By text brings 50 down to 20', async () => {
    mount(<SignalSearch />)
    expect(screen.queryByRole('button', { name: '50' })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'By text' }))
    fireEvent.click(screen.getByRole('button', { name: '50' }))
    fireEvent.click(screen.getByRole('button', { name: 'By track' }))
    await screen.findByRole('option', { name: 'Song 1' })
    fireEvent.change(screen.getByRole('combobox'), { target: { value: 'Song 1' } })
    fireEvent.click(screen.getByRole('button', { name: /Find Similar/ }))
    await waitFor(() => expect(requests.some((r) => r.path.includes('/similar/'))).toBe(true))
    expect(requests.find((r) => r.path.includes('/similar/'))!.path).toContain('k=20')
  })

  it('UI-29: an empty library names the command that fills it', async () => {
    answers = [[/^\/library\?/, { songs: [], stats: { total_songs: 0 } }]]
    mount(<SetBuilder />)
    expect(await screen.findByText('./start.sh scan <folder>')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Operations/ })).not.toBeInTheDocument()
  })

  it.each([['Library Atlas', LibraryAtlas], ['Set Builder', SetBuilder]])(
    'an empty library names the command that adds your own file (%s)', async (_, Page) => {
      answers = [[/^\/library\?/, { songs: [], stats: { total_songs: 0 } }]]
      mount(<Page />)
      expect(await screen.findByText(/remixmate add <file>/)).toBeInTheDocument()
      expect(screen.getByText('./start.sh scan <folder>')).toBeInTheDocument()
    })

  it('UI-37: reads every page of a library larger than one page', async () => {
    answers = [
      [/^\/library\?.*page=1/, { songs: SONGS.slice(0, 5), stats: { total_songs: 9 } }],
      [/^\/library\?.*page=2/, { songs: SONGS.slice(5), stats: { total_songs: 9 } }],
    ]
    expect(await libraryApi.list()).toHaveLength(9)
    expect(requests.every((r) => r.path.includes('sizes=false'))).toBe(true)
  })
})

describe('Library Atlas', () => {
  it('UI-13: only the operator sees delete, scan and split', async () => {
    answers = [
      [/^\/features/, { ...FEATURES, operator: false }],
      [/^\/library\?/, { songs: [{ ...SONGS[0], has_analysis: false }], stats: { total_songs: 1 } }],
    ]
    mount(<LibraryAtlas />)
    await waitFor(() => expect(requests.some((r) => r.path.startsWith('/features'))).toBe(true))
    expect(await screen.findByRole('button', { name: /Favorites/ })).toBeInTheDocument()
    for (const name of [/Scan for broken/, /Analyze missing/, 'Delete track', 'Split stems']) {
      expect(screen.queryByRole('button', { name })).not.toBeInTheDocument()
    }
  })

  it('UI-13: a refused action is shown, not swallowed', async () => {
    answers = [[/^\/library\/scan-broken/, { detail: 'admin access required' }, 403]]
    mount(<LibraryAtlas />)
    fireEvent.click(await screen.findByRole('button', { name: /Scan for broken/ }))
    expect(await screen.findByText('Could not start the scan: admin access required')).toBeInTheDocument()
  })
})

it('UI-30: popping the widget out keeps the picked song', async () => {
  const doc = document.implementation.createHTMLDocument('pip')
  const pip = { document: doc, addEventListener: () => {}, close: () => {} }
  vi.stubGlobal('documentPictureInPicture', { requestWindow: async () => pip })
  mount(<Widget />)
  fireEvent.change(await screen.findByPlaceholderText('Search your library…'), { target: { value: 'Song 3' } })
  fireEvent.click(await screen.findByRole('button', { name: 'Song 3' }))
  fireEvent.click(screen.getByTitle(/Float on top/))
  await waitFor(() => expect(doc.body.querySelector('.wgt-now__name')?.textContent).toBe('Song 3'))
})

describe('request errors', () => {
  it('UI-22: people read a sentence, never the JSON or the proxy page', () => {
    const say = (status: number, body: string) => errorText(new ApiError(status, '/x', body))
    expect(say(404, '{"detail":"Song not found"}')).toBe('Song not found')
    expect(say(422, '{"detail":[{"loc":["body","songs"],"msg":"too long"}]}')).toBe('songs: too long')
    expect(say(502, '<html>Bad Gateway</html>')).toBe('The server had a problem (502).')
    expect(say(0, 'request timed out after 30000ms')).toBe('The server took too long to answer. Try again.')
    expect(errorText('odd', 'Failed')).toBe('Failed')
  })

  it('UI-38: the account export goes through the client that signs out on 401', async () => {
    const signOut = vi.fn()
    setUnauthorizedHandler(signOut)
    answers = [[/^\/account\/export/, 'no', 401]]
    await expect(requestRaw('GET', '/account/export')).rejects.toBeInstanceOf(ApiError)
    expect(signOut).toHaveBeenCalledOnce()
    setUnauthorizedHandler(null)
  })
})

describe('player', () => {
  // Hosted, the API sits on another domain: without this the browser drops the session cookie and the audio is a 401.
  it.each([
    ['Mix Deck', '/mix-deck?song_a=Song%201&song_b=Song%202', MixDeck, 2],
    ['Mix Vault', '/mix-vault', MixVault, 1],
  ])('UI-03: the waveforms on %s ask for their audio with the session cookie', async (_, route, Page, count) => {
    answers = [[/^\/jobs/, [{ ...restJob('mix', { song_a: 'A', song_b: 'B' }), result: { stream_url: '/outputs/dj_x/mix.wav' } }]]]
    mount(<Page />, route)
    await waitFor(() => expect(waveforms).toHaveLength(count))
    for (const { fetchParams } of waveforms) expect(fetchParams).toEqual({ credentials: 'include' })
  })

  it('UI-04, UI-25: sends the cookie, and volume and EQ set before the first play are applied', async () => {
    const node = () => ({
      gain: { value: 0 }, frequency: { value: 0 }, Q: { value: 0 },
      connect(next: unknown) { return next },
    })
    const made: ReturnType<typeof node>[] = []
    const track = () => { const n = node(); made.push(n); return n }
    class FakeContext {
      state = 'running'
      destination = {}
      createMediaElementSource = track
      createBiquadFilter = track
      createGain = track
      createAnalyser = track
    }
    vi.stubGlobal('AudioContext', FakeContext)
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue()
    vi.resetModules()
    const { playerEngine } = await import('@/lib/playerEngine')
    expect(playerEngine.audio.crossOrigin).toBe('use-credentials')
    playerEngine.setVolume(0.3)
    playerEngine.setEq('bass', -6)
    await playerEngine.play('/x.wav')
    const [, bass, , , gain] = made
    expect(bass.gain.value).toBe(-6)
    expect(gain.gain.value).toBe(0.3)
    expect(playerEngine.audio.volume).toBe(1)
  })
})
