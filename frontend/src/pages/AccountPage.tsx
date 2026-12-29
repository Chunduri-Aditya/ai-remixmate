/* ============================================================
   AI RemixMate — Account
   Who is signed in, export of the user's data, and account
   deletion gated by typing DELETE. Delete is off in local mode.
   ============================================================ */
import { useState } from 'react'
import { UserRound } from 'lucide-react'
import { errorText, requestRaw } from '@/lib/api'
import { authConfigured } from '@/lib/supabase'
import { useAuth } from '@/shell/authContext'
import './PageBase.css'
import './AccountPage.css'

const CONFIRM_WORD = 'DELETE'

// An export zips every mix of the user, which can take a while to start.
const EXPORT_TIMEOUT_MS = 300_000

/** Account page: signed in email (or "local"), Export, and gated Delete. */
export default function AccountPage() {
  const { user, session, signOut } = useAuth()
  const authOn = authConfigured
  const email = user?.email ?? session?.user.email ?? null

  const [confirm, setConfirm] = useState('')
  const [busy, setBusy] = useState<'export' | 'delete' | null>(null)
  const [error, setError] = useState<string | null>(null)

  const canDelete = authOn && confirm === CONFIRM_WORD && busy === null

  async function onExport() {
    setBusy('export')
    setError(null)
    try {
      const res = await requestRaw('GET', '/account/export', undefined, EXPORT_TIMEOUT_MS)
      const blob = await res.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = 'remixmate-account-export.zip'
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(url)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(null)
    }
  }

  async function onDelete() {
    if (!canDelete) return
    setBusy('delete')
    setError(null)
    try {
      await requestRaw('DELETE', '/account')
      await signOut()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="page-base">
      <header className="page-base__header">
        <UserRound size={20} strokeWidth={1.5} className="page-base__header-icon" />
        <div style={{ flex: 1 }}>
          <h1 className="page-base__title font-display">Account</h1>
          <p className="page-base__sub text-muted">
            Signed in as <span className="font-mono">{authOn ? email ?? 'unknown' : 'local'}</span>
          </p>
        </div>
      </header>

      <div className="page-base__body acct-body">
        <section className="acct-section">
          <h2 className="acct-section__title">Export your data</h2>
          <p className="text-muted acct-section__text">
            Download a zip of your mix manifests, crates, and favorites.
          </p>
          <button type="button" className="acct-btn" onClick={() => void onExport()} disabled={busy !== null}>
            {busy === 'export' ? 'Exporting…' : 'Export'}
          </button>
        </section>

        <section className="acct-section acct-section--danger">
          <h2 className="acct-section__title">Delete everything</h2>
          <p className="text-muted acct-section__text">
            Removes your rows, files, audit lines, and the sign in user. This cannot be undone.
            Type {CONFIRM_WORD} to confirm.
          </p>
          {!authOn && (
            <p className="acct-note">Auth is not configured, so there is no hosted account to delete.</p>
          )}
          <div className="acct-confirm">
            <input
              type="text"
              className="acct-input"
              aria-label={`Type ${CONFIRM_WORD} to confirm`}
              value={confirm}
              onChange={(e) => setConfirm(e.target.value)}
              disabled={!authOn}
              autoComplete="off"
            />
            <button
              type="button"
              className="acct-btn acct-btn--danger"
              onClick={() => void onDelete()}
              disabled={!canDelete}
            >
              {busy === 'delete' ? 'Deleting…' : 'Delete'}
            </button>
          </div>
        </section>

        {error && <p className="acct-error" role="alert">{error}</p>}
      </div>
    </div>
  )
}
