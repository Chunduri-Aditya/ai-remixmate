import { useFeatures } from '@/hooks/useFeatures'
import './ShortcutsModal.css'

const SHORTCUTS: { keys: string; desc: string; generative?: boolean }[] = [
  { keys: 'Space', desc: 'Play or pause the active Mix Deck track' },
  { keys: '⌘/Ctrl K', desc: 'Focus Library Atlas search' },
  { keys: '⌘/Ctrl 1–8', desc: 'Open a page, in the order of the left rail' },
  { keys: 'g → m', desc: 'Mission Control' },
  { keys: 'g → l', desc: 'Library Atlas' },
  { keys: 'g → x', desc: 'Mix Deck' },
  { keys: 'g → s', desc: 'Set Builder' },
  { keys: 'g → q', desc: 'Signal Search' },
  { keys: 'g → a', desc: 'AI Lab', generative: true },
  { keys: 'g → v', desc: 'Mix Vault' },
  { keys: 'g → o', desc: 'Operations' },
  { keys: 'i',     desc: 'Open or close the inspector (jobs, activity, system)' },
  { keys: '?',     desc: 'Show this help' },
  { keys: 'Esc',   desc: 'Close this help, else the inspector' },
]

export function ShortcutsModal({ onClose }: { onClose: () => void }) {
  const generative = useFeatures().data?.generative === true
  const shortcuts = SHORTCUTS.filter((s) => !s.generative || generative)
  return (
    <div className="shortcuts-backdrop" onClick={onClose}>
      <div className="shortcuts-modal" onClick={(e) => e.stopPropagation()}>
        <h3 className="shortcuts-modal__title font-display">Keyboard shortcuts</h3>
        <div className="shortcuts-modal__list">
          {shortcuts.map((s) => (
            <div key={s.keys} className="shortcuts-modal__row">
              <kbd className="shortcuts-modal__kbd font-mono">{s.keys}</kbd>
              <span className="text-secondary">{s.desc}</span>
            </div>
          ))}
        </div>
        <button className="shortcuts-modal__close text-muted" onClick={onClose}>
          Close
        </button>
      </div>
    </div>
  )
}
