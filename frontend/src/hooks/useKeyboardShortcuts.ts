import { useEffect, useRef } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { useAppStore } from '@/stores/appStore'
import { useFeatures } from '@/hooks/useFeatures'
import type { NavDestination } from '@/types'

const NAV_MAP: Record<string, string> = {
  m: '/mission-control',
  l: '/library-atlas',
  x: '/mix-deck',
  s: '/set-builder',
  q: '/signal-search',
  a: '/ai-lab',
  v: '/mix-vault',
  o: '/operations',
}

const NUMBER_NAV: Array<{ id: NavDestination; path: string }> = [
  { id: 'mission-control', path: '/mission-control' },
  { id: 'library-atlas', path: '/library-atlas' },
  { id: 'mix-deck', path: '/mix-deck' },
  { id: 'set-builder', path: '/set-builder' },
  { id: 'signal-search', path: '/signal-search' },
  { id: 'ai-lab', path: '/ai-lab' },
  { id: 'mix-vault', path: '/mix-vault' },
  { id: 'operations', path: '/operations' },
]

const MIX_DECK_TOGGLE_EVENT = 'remixmate:mixdeck-toggle-playback'

function isTypingTarget(target: EventTarget | null) {
  if (!(target instanceof HTMLElement)) return false
  return Boolean(target.closest('input, textarea, select, [contenteditable="true"]'))
}

export function useKeyboardShortcuts(
  helpOpen: boolean,
  setHelpOpen: (open: boolean) => void,
) {
  const navigate = useNavigate()
  const location = useLocation()
  const inspectorOpen = useAppStore((s) => s.inspectorOpen)
  const toggleInspector = useAppStore((s) => s.toggleInspector)
  const { data: features } = useFeatures()
  const generative = features?.generative === true
  const gPressed = useRef(false)
  const timer    = useRef<ReturnType<typeof setTimeout>>()

  useEffect(() => {
    function focusLibrarySearch(attempt = 0) {
      const input = document.querySelector<HTMLInputElement>('[data-library-search-input]')
      if (input) {
        input.focus()
        input.select()
        return
      }
      if (attempt < 12) {
        window.setTimeout(() => focusLibrarySearch(attempt + 1), 50)
      }
    }

    function handler(e: KeyboardEvent) {
      if (isTypingTarget(e.target)) return

      const hasCommandModifier = e.metaKey || e.ctrlKey
      const key = e.key.toLowerCase()

      if (hasCommandModifier && key === 'k') {
        e.preventDefault()
        navigate('/library-atlas')
        window.setTimeout(() => focusLibrarySearch(), 0)
        return
      }

      if (hasCommandModifier && /^[1-8]$/.test(e.key)) {
        e.preventDefault()
        // Same order as the rail, which leaves AI Lab out while it is off.
        const pages = NUMBER_NAV.filter((item) => item.id !== 'ai-lab' || generative)
        const destination = pages[Number(e.key) - 1]
        if (destination) navigate(destination.path)
        return
      }

      if (hasCommandModifier) return

      if (e.key === ' ' && location.pathname.startsWith('/mix-deck')) {
        e.preventDefault()
        window.dispatchEvent(new Event(MIX_DECK_TOGGLE_EVENT))
        return
      }

      if (e.key === '?') { setHelpOpen(true); return }
      if (e.key === 'Escape') {
        // One layer at a time: the help, then the inspector.
        if (helpOpen) setHelpOpen(false)
        else if (inspectorOpen) toggleInspector()
        return
      }
      if (e.key === 'i' && !gPressed.current) { toggleInspector(); return }

      if (e.key === 'g') {
        gPressed.current = true
        clearTimeout(timer.current)
        timer.current = setTimeout(() => { gPressed.current = false }, 1000)
        return
      }

      if (gPressed.current && NAV_MAP[e.key]) {
        gPressed.current = false
        if (e.key === 'a' && !generative) return
        navigate(NAV_MAP[e.key])
      }
    }

    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [navigate, location.pathname, helpOpen, setHelpOpen, inspectorOpen, toggleInspector, generative])
}
