import { createElement } from 'react'
import { cleanup, render } from '@testing-library/react'
import { afterEach } from 'vitest'
import { CamelotWheel } from '../CamelotWheel'
import { parseCamelot } from '../camelotKey'

afterEach(cleanup)

describe('parseCamelot', () => {
  it('reads both rings',        () => expect(parseCamelot('8B')).toEqual({ pos: 8, type: 'B' }))
  it('reads two digit codes',   () => expect(parseCamelot('12a')).toEqual({ pos: 12, type: 'A' }))
  it('rejects 0 and 13',        () => expect([parseCamelot('0A'), parseCamelot('13B')]).toEqual([undefined, undefined]))
  it('rejects a note name',     () => expect(parseCamelot('C major')).toBeUndefined())
  it('rejects a missing code',  () => expect([parseCamelot(undefined), parseCamelot(null)]).toEqual([undefined, undefined]))
})

describe('CamelotWheel', () => {
  // UI-01: C major is 8B and A minor is 8A, the codes the chips beside it show.
  it('lights exactly the segments of the two codes it is given', () => {
    const { container } = render(createElement(CamelotWheel, { camelotA: '8B', camelotB: '8A' }))
    const lit = [...container.querySelectorAll('path')]
      .map((p, i) => (p.getAttribute('opacity') === '1' ? `${Math.floor(i / 2) + 1}${i % 2 ? 'B' : 'A'}` : null))
      .filter(Boolean)
    expect(lit.sort()).toEqual(['8A', '8B'])
  })
})
