import type { Point } from './types'

// Shoelace area of a ring, independent of winding order.
export function polygonArea(points: Point[]): number {
  if (points.length < 3) return 0
  let area = 0
  const n = points.length
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n
    area += points[i][0] * points[j][1]
    area -= points[j][0] * points[i][1]
  }
  return Math.abs(area) / 2
}

// Ray casting.
export function pointInPolygon(point: Point, ring: Point[]): boolean {
  const [x, y] = point
  let inside = false
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i]
    const [xj, yj] = ring[j]
    if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) inside = !inside
  }
  return inside
}

function distanceToChord(p: Point, a: Point, b: Point): number {
  const dx = b[0] - a[0]
  const dy = b[1] - a[1]
  const len = Math.hypot(dx, dy)
  if (len === 0) return Math.hypot(p[0] - a[0], p[1] - a[1])
  return Math.abs(dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]) / len
}

// Ramer-Douglas-Peucker on an open polyline. The two end points always stay.
export function simplifyPolyline(points: Point[], epsilon: number): Point[] {
  if (points.length < 3) return points.slice()
  const first = points[0]
  const last = points[points.length - 1]
  let dmax = 0
  let index = 0
  for (let i = 1; i < points.length - 1; i++) {
    const d = distanceToChord(points[i], first, last)
    if (d > dmax) {
      dmax = d
      index = i
    }
  }
  if (dmax <= epsilon) return [first, last]
  const left = simplifyPolyline(points.slice(0, index + 1), epsilon)
  const right = simplifyPolyline(points.slice(index), epsilon)
  return left.slice(0, -1).concat(right)
}

// Ramer-Douglas-Peucker on a closed ring, with the tolerance given as a fraction of the ring's perimeter.
// The ring is split at the vertex farthest from its first vertex, so no corner is treated as an end point by accident.
export function simplifyRing(ring: Point[], toleranceFraction: number): Point[] {
  if (ring.length < 4) return ring.slice()
  let perimeter = 0
  for (let i = 0; i < ring.length; i++) {
    const next = ring[(i + 1) % ring.length]
    perimeter += Math.hypot(next[0] - ring[i][0], next[1] - ring[i][1])
  }
  const epsilon = toleranceFraction * perimeter
  let split = 0
  let farthest = -1
  for (let i = 1; i < ring.length; i++) {
    const d = Math.hypot(ring[i][0] - ring[0][0], ring[i][1] - ring[0][1])
    if (d > farthest) {
      farthest = d
      split = i
    }
  }
  const firstHalf = simplifyPolyline(ring.slice(0, split + 1), epsilon)
  const secondHalf = simplifyPolyline(ring.slice(split).concat([ring[0]]), epsilon)
  return firstHalf.slice(0, -1).concat(secondHalf.slice(0, -1))
}

// Removes one vertex and keeps the order, unless that would leave fewer than three.
export function removeVertex(points: Point[], index: number): Point[] {
  if (points.length <= 3) return points
  return points.filter((_, i) => i !== index)
}
