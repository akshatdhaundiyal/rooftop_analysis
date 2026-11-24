import { describe, it, expect } from 'vitest'
import { polygonArea, pointInPolygon, simplifyPolyline, simplifyRing, removeVertex } from '../app/utils/geometry'
import type { Point } from '../app/utils/types'

const rect: Point[] = [[0, 0], [10, 0], [10, 20], [0, 20]]

describe('polygonArea', () => {
  it('is 200 for a 10 by 20 rectangle in either winding order', () => {
    expect(polygonArea(rect)).toBe(200)
    expect(polygonArea([...rect].reverse())).toBe(200)
  })

  it('is 0 with fewer than three points', () => {
    expect(polygonArea([])).toBe(0)
    expect(polygonArea([[0, 0], [5, 5]])).toBe(0)
  })
})

describe('pointInPolygon', () => {
  const square: Point[] = [[0, 0], [10, 0], [10, 10], [0, 10]]

  it('is true at the centre of a square', () => {
    expect(pointInPolygon([5, 5], square)).toBe(true)
  })

  it('is false outside the square', () => {
    expect(pointInPolygon([15, 5], square)).toBe(false)
    expect(pointInPolygon([5, -1], square)).toBe(false)
  })
})

describe('simplifyPolyline', () => {
  it('reduces ten collinear points to the two ends', () => {
    const line: Point[] = Array.from({ length: 10 }, (_, i) => [i, 2 * i] as Point)
    expect(simplifyPolyline(line, 0.5)).toEqual([[0, 0], [9, 18]])
  })

  it('keeps a corner that is farther than the tolerance from the chord', () => {
    const bent: Point[] = [[0, 0], [5, 0], [10, 0], [10, 5], [10, 10]]
    expect(simplifyPolyline(bent, 0.5)).toEqual([[0, 0], [10, 0], [10, 10]])
  })

  it('keeps every point when the tolerance is zero and the line bends', () => {
    const zigzag: Point[] = [[0, 0], [1, 1], [2, 0], [3, 1]]
    expect(simplifyPolyline(zigzag, 0)).toEqual(zigzag)
  })
})

describe('simplifyRing', () => {
  it('reduces a noisy rectangle outline to its four corners', () => {
    // 100 x 50 rectangle, a vertex every 10 px, each edge midpoint pushed 1 px off the edge.
    const ring: Point[] = [
      [0, 0], [10, 1], [20, 0], [30, 1], [40, 0], [50, 1], [60, 0], [70, 1], [80, 0], [90, 1],
      [100, 0], [99, 10], [100, 20], [99, 30], [100, 40], [99, 50 - 0],
      [100, 50], [90, 49], [80, 50], [70, 49], [60, 50], [50, 49], [40, 50], [30, 49], [20, 50], [10, 49],
      [0, 50], [1, 40], [0, 30], [1, 20], [0, 10]
    ]
    // perimeter ~300, tolerance 0.02 of it is ~6 px
    const out = simplifyRing(ring, 0.02)
    expect(out).toHaveLength(4)
    const corners: Point[] = [[0, 0], [100, 0], [100, 50], [0, 50]]
    for (const c of corners) {
      expect(out.some(p => Math.hypot(p[0] - c[0], p[1] - c[1]) <= 2)).toBe(true)
    }
  })

  it('returns the ring unchanged when the tolerance is zero', () => {
    const ring: Point[] = [[0, 0], [10, 0], [10, 10], [5, 12], [0, 10]]
    expect(simplifyRing(ring, 0)).toEqual(ring)
  })
})

describe('removeVertex', () => {
  const five: Point[] = [[0, 0], [4, 0], [6, 3], [4, 6], [0, 6]]

  it('drops the chosen vertex of a five-vertex roof and keeps the order', () => {
    expect(removeVertex(five, 2)).toEqual([[0, 0], [4, 0], [4, 6], [0, 6]])
  })

  it('leaves a three-vertex roof unchanged', () => {
    const tri: Point[] = [[0, 0], [4, 0], [0, 4]]
    expect(removeVertex(tri, 1)).toEqual(tri)
  })
})
