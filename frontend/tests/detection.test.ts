import { describe, it, expect } from 'vitest'
import { detectRoofs } from '../app/utils/detection'

interface Rect { x0: number; y0: number; x1: number; y1: number } // x1/y1 exclusive

function makeImage(w: number, h: number, rects: Rect[], bg = 30, fg = 220) {
  const data = new Uint8ClampedArray(w * h * 4)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const inside = rects.some(r => x >= r.x0 && x < r.x1 && y >= r.y0 && y < r.y1)
      const v = inside ? fg : bg
      const i = (y * w + x) * 4
      data[i] = v
      data[i + 1] = v
      data[i + 2] = v
      data[i + 3] = 255
    }
  }
  return data
}

function bbox(points: [number, number][]) {
  const xs = points.map(p => p[0])
  const ys = points.map(p => p[1])
  return { x0: Math.min(...xs), y0: Math.min(...ys), x1: Math.max(...xs), y1: Math.max(...ys) }
}

function expectNear(actual: Rect, expected: Rect, tol: number) {
  expect(Math.abs(actual.x0 - expected.x0)).toBeLessThanOrEqual(tol)
  expect(Math.abs(actual.y0 - expected.y0)).toBeLessThanOrEqual(tol)
  expect(Math.abs(actual.x1 - expected.x1)).toBeLessThanOrEqual(tol)
  expect(Math.abs(actual.y1 - expected.y1)).toBeLessThanOrEqual(tol)
}

describe('detectRoofs', () => {
  const W = 400
  const H = 300
  const a: Rect = { x0: 100, y0: 80, x1: 260, y1: 200 }
  const b: Rect = { x0: 300, y0: 40, x1: 370, y1: 120 }

  it('finds one polygon around a bright rectangle on a dark background', () => {
    const polys = detectRoofs(makeImage(W, H, [a]), W, H)
    expect(polys).toHaveLength(1)
    expectNear(bbox(polys[0].points), a, 3)
  })

  it('finds a polygon for each of two separated rectangles', () => {
    const polys = detectRoofs(makeImage(W, H, [a, b]), W, H)
    expect(polys).toHaveLength(2)
    const boxes = polys.map(p => bbox(p.points)).sort((p, q) => p.x0 - q.x0)
    expectNear(boxes[0], a, 3)
    expectNear(boxes[1], b, 3)
  })

  it('returns an empty list for a uniform image', () => {
    expect(detectRoofs(makeImage(W, H, []), W, H)).toEqual([])
  })

  it('returns identical output when run twice on the same pixels', () => {
    const data = makeImage(W, H, [a, b])
    expect(detectRoofs(data, W, H)).toEqual(detectRoofs(data, W, H))
  })

  it('drops a region smaller than the minimum area', () => {
    const speck: Rect = { x0: 20, y0: 20, x1: 28, y1: 28 } // 8 x 8
    const polys = detectRoofs(makeImage(W, H, [a, speck]), W, H)
    expect(polys).toHaveLength(1)
    expectNear(bbox(polys[0].points), a, 3)
    expect(detectRoofs(makeImage(W, H, [speck]), W, H)).toEqual([])
  })
})
