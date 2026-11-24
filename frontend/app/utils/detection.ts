import type { Point, Polygon } from './types'
import { simplifyRing } from './geometry'

const EDGE_THRESHOLD = 35
const SIMPLIFY_TOLERANCE = 0.01 // fraction of the outline's perimeter
const MIN_AREA_FRACTION = 0.001 // of the image area
const MAX_AREA_FRACTION = 0.25

function grayscale(data: ArrayLike<number>, w: number, h: number): Float32Array {
  const gray = new Float32Array(w * h)
  for (let i = 0; i < w * h; i++) {
    gray[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]
  }
  return gray
}

// Sobel gradient magnitude above the threshold. The one-pixel border is never an edge.
function edgeMask(gray: Float32Array, w: number, h: number): Uint8Array {
  const edge = new Uint8Array(w * h)
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x
      const gx =
        -gray[i - w - 1] + gray[i - w + 1] +
        -2 * gray[i - 1] + 2 * gray[i + 1] +
        -gray[i + w - 1] + gray[i + w + 1]
      const gy =
        -gray[i - w - 1] - 2 * gray[i - w] - gray[i - w + 1] +
        gray[i + w - 1] + 2 * gray[i + w] + gray[i + w + 1]
      if (Math.sqrt(gx * gx + gy * gy) > EDGE_THRESHOLD) edge[i] = 1
    }
  }
  return edge
}

// 3x3 dilation or erosion of a binary mask. Pixels outside the image count as unset for dilation and set for erosion.
function morph(mask: Uint8Array, w: number, h: number, dilate: boolean): Uint8Array {
  const out = new Uint8Array(w * h)
  const outside = dilate ? 0 : 1
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let result = dilate ? 0 : 1
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx
          const ny = y + dy
          const v = nx < 0 || ny < 0 || nx >= w || ny >= h ? outside : mask[ny * w + nx]
          if (dilate && v) result = 1
          if (!dilate && !v) result = 0
        }
      }
      out[y * w + x] = result
    }
  }
  return out
}

// Closing (dilate then erode) seals gaps of up to two pixels in a broken edge, so the region it encloses stays in one piece.
function close(mask: Uint8Array, w: number, h: number): Uint8Array {
  return morph(morph(mask, w, h, true), w, h, false)
}

interface Region {
  id: number
  area: number
  startX: number
  startY: number
}

// 4-connected components of the non-edge pixels, numbered from 1 in scan order.
// Components that touch the image border are the surroundings, not enclosed regions, and get label -1.
function labelEnclosedRegions(edge: Uint8Array, w: number, h: number): { labels: Int32Array; regions: Region[] } {
  const labels = new Int32Array(w * h)
  const regions: Region[] = []
  const stack = new Int32Array(w * h)
  const members = new Int32Array(w * h)
  let next = 1
  for (let start = 0; start < w * h; start++) {
    if (edge[start] || labels[start]) continue
    let top = 0
    let count = 0
    let touchesBorder = false
    stack[top++] = start
    labels[start] = next
    while (top > 0) {
      const i = stack[--top]
      members[count++] = i
      const x = i % w
      const y = (i - x) / w
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1) touchesBorder = true
      const neighbours = [
        x > 0 ? i - 1 : -1,
        x < w - 1 ? i + 1 : -1,
        y > 0 ? i - w : -1,
        y < h - 1 ? i + w : -1
      ]
      for (const n of neighbours) {
        if (n >= 0 && !edge[n] && !labels[n]) {
          labels[n] = next
          stack[top++] = n
        }
      }
    }
    if (touchesBorder) {
      for (let k = 0; k < count; k++) labels[members[k]] = -1
    } else {
      regions.push({ id: next, area: count, startX: start % w, startY: Math.floor(start / w) })
    }
    next++
  }
  return { labels, regions }
}

// Headings as (dx, dy), clockwise in image coordinates: east, south, west, north.
const HEADINGS: Point[] = [[1, 0], [0, 1], [-1, 0], [0, -1]]

// Walks the pixel edges around the outside of one region with the region on the right-hand side.
// Returns the corner vertices of the stair-stepped outline, in pixel-corner coordinates.
function traceOutline(labels: Int32Array, w: number, h: number, region: Region): Point[] {
  const inRegion = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && labels[y * w + x] === region.id
  const vertices: Point[] = []
  const startX = region.startX
  const startY = region.startY
  let x = startX
  let y = startY
  let heading = 0 // the first pixel in scan order has its top edge on the outline, so the walk starts heading east
  do {
    x += HEADINGS[heading][0]
    y += HEADINGS[heading][1]
    let aheadLeft: boolean
    let aheadRight: boolean
    switch (heading) {
      case 0: aheadLeft = inRegion(x, y - 1); aheadRight = inRegion(x, y); break
      case 1: aheadLeft = inRegion(x, y); aheadRight = inRegion(x - 1, y); break
      case 2: aheadLeft = inRegion(x - 1, y); aheadRight = inRegion(x - 1, y - 1); break
      default: aheadLeft = inRegion(x - 1, y - 1); aheadRight = inRegion(x, y - 1); break
    }
    let turn = 0 // 0 straight, 1 right, 3 left
    if (!aheadRight) turn = 1
    else if (aheadLeft) turn = 3
    if (turn !== 0) vertices.push([x, y])
    heading = (heading + turn) % 4
  } while (x !== startX || y !== startY || heading !== 0)
  return vertices
}

// Finds roof outlines in the RGBA pixels of the full-resolution image. The same pixels always give the same polygons.
export function detectRoofs(data: ArrayLike<number>, width: number, height: number): Polygon[] {
  const gray = grayscale(data, width, height)
  const edge = close(edgeMask(gray, width, height), width, height)
  const { labels, regions } = labelEnclosedRegions(edge, width, height)
  const minArea = MIN_AREA_FRACTION * width * height
  const maxArea = MAX_AREA_FRACTION * width * height

  const polygons: Polygon[] = []
  for (const region of regions) {
    if (region.area < minArea || region.area > maxArea) continue
    const ring = simplifyRing(traceOutline(labels, width, height, region), SIMPLIFY_TOLERANCE)
    if (ring.length < 3) continue
    const id = polygons.length + 1
    polygons.push({ id, points: ring, label: `roof_${id}` })
  }
  return polygons
}
