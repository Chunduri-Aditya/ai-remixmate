/* ============================================================
   Camelot code parsing for the Camelot wheel.

   The API sends the code with every song (scripts/core/key_detection.py
   is the one place that turns a key into a code), so the wheel reads the
   code and never a note name. Split out of CamelotWheel.tsx because
   react-refresh/only-export-components wants component files to export
   components and nothing else.
   ============================================================ */

export interface CamelotCode { pos: number; type: 'A' | 'B' }

/** "8B" -> { pos: 8, type: 'B' }; undefined for anything that is not a code. */
export function parseCamelot(code?: string | null): CamelotCode | undefined {
  const m = /^(1[0-2]|[1-9])([AB])$/i.exec(code?.trim() ?? '')
  if (!m) return undefined
  return { pos: Number(m[1]), type: m[2].toUpperCase() as 'A' | 'B' }
}
