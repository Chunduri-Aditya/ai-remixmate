/**
 * Operations storage panel (backlog UI-07, UI-28): a prune is previewed, then
 * confirmed on a second button that names the count; the numbers are for
 * everyone, the buttons only for the operator. The note above the panels says
 * how to add a song, with a space before each command.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import Operations from '@/pages/Operations'

const STORAGE = {
  library_dir: 'library', outputs_dir: 'outputs', total_songs: 3, total_size_gb: 1.2, cap_gb: 50, within_cap: true,
  songs_with_full_wav: 2, songs_stems_only: 1, prune_on_download: true, keep_raw_after_separation: false,
}

let posts: string[] = []

function mount(operator: boolean) {
  posts = []
  vi.stubGlobal('fetch', async (input: string | URL, init?: RequestInit) => {
    const path = String(input).replace(/^https?:\/\/[^/]+/, '').replace(/^\/api/, '')
    const reply = (body: unknown) =>
      ({ ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) }) as Response
    if (init?.method === 'POST') {
      posts.push(path)
      const dry = path.includes('dry_run=true')
      return reply({ pruned: ['Song A', 'Song B'], freed_mb: 84, dry_run: dry })
    }
    if (path === '/features') return reply({ operator, generative: false, stem_split: false, auth: false })
    if (path === '/library/storage') return reply(STORAGE)
    return reply({ fully_processed: [], stems_only: [], analysis_only: [], unprocessed: [], total: 0, generated_at: 0 })
  })
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={qc}>
      <MemoryRouter><Operations /></MemoryRouter>
    </QueryClientProvider>,
  )
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('storage prune', () => {
  it('asks the server for a dry run first and deletes only after the second button', async () => {
    mount(true)
    fireEvent.click(await screen.findByRole('button', { name: /Prune source WAVs/ }))
    expect(await screen.findByText(/would delete the original full mix of 2 songs/)).toBeInTheDocument()
    expect(screen.getByText('Song A')).toBeInTheDocument()
    expect(posts).toEqual(['/library/storage/prune?dry_run=true'])

    fireEvent.click(screen.getByRole('button', { name: 'Delete the full mix of 2 songs' }))
    expect(await screen.findByText(/Deleted the full mix of 2 songs/)).toBeInTheDocument()
    expect(posts).toEqual(['/library/storage/prune?dry_run=true', '/library/storage/prune?dry_run=false'])
  })

  it('Keep them backs out without a delete request', async () => {
    mount(true)
    fireEvent.click(await screen.findByRole('button', { name: /Prune source WAVs/ }))
    fireEvent.click(await screen.findByRole('button', { name: 'Keep them' }))
    await waitFor(() => expect(screen.queryByText('Song A')).not.toBeInTheDocument())
    expect(posts).toEqual(['/library/storage/prune?dry_run=true'])
  })
})

describe('someone who is not the operator', () => {
  it('sees the storage numbers and no button that changes them', async () => {
    mount(false)
    expect(await screen.findByText('1.2 / 50 GB')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Prune|eviction/ })).not.toBeInTheDocument()
  })
})

describe('the note on adding songs', () => {
  it('keeps a space between the words and each command', () => {
    mount(false)
    const note = screen.getByText(/Songs are added from the terminal/)
    expect(note.textContent).toContain('your own file with .venv/bin/remixmate add <file>, a Creative-Commons track')
    expect(note.textContent).toContain('ingest tool (python -m scripts.download). This page')
  })
})
