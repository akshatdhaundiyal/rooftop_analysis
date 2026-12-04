import { describe, it, expect } from 'vitest'
import { parseGeoJson } from '../app/utils/geojson'

const displayed = { width: 1024, height: 1024 }

function feature(id: number, ring: [number, number][], extra: Record<string, unknown> = {}) {
  const first = ring[0]
  return {
    type: 'Feature',
    properties: { id, label: `roof_${id}`, confidence: 0.5 + id / 10, area_px: 100, pixel_ring: ring, ...extra },
    geometry: {
      type: 'Polygon',
      coordinates: [[...ring.map(([x, y]) => [174.7 + x * 1e-6, -36.8 - y * 1e-6]), [174.7 + first[0] * 1e-6, -36.8 - first[1] * 1e-6]]]
    }
  }
}

function collection(features: unknown[], meta: Record<string, unknown> = {}) {
  return JSON.stringify({
    type: 'FeatureCollection',
    rooftop_meta: {
      image_name: 'patch_0001.png',
      image_width: 1024,
      image_height: 1024,
      gsd_m_per_px: null,
      georeferenced: false,
      model_type: 'unet',
      ...meta
    },
    features
  })
}

const squareA: [number, number][] = [[10, 10], [60, 10], [60, 60], [10, 60]]
const squareB: [number, number][] = [[200, 100], [300, 100], [300, 180], [200, 180]]

function ok(result: ReturnType<typeof parseGeoJson>) {
  if (!result.ok) throw new Error('expected a successful parse, got: ' + result.message)
  return result
}

describe('parseGeoJson', () => {
  it('turns two features into two polygons with their confidence and labels', () => {
    const result = ok(parseGeoJson(collection([feature(1, squareA), feature(2, squareB)]), displayed))
    expect(result.polygons).toHaveLength(2)
    expect(result.polygons[0]).toEqual({ id: 1, points: squareA, label: 'roof_1', confidence: 0.6 })
    expect(result.polygons[1]).toEqual({ id: 2, points: squareB, label: 'roof_2', confidence: 0.7 })
    expect(result.skipped).toBe(0)
    expect(result.warning).toBeNull()
  })

  it('carries a feature defects list onto its polygon', () => {
    const defects = [{ category: 'rust_or_corrosion', severity: 'high', note: 'streaks along the ridge' }]
    const result = ok(parseGeoJson(collection([feature(1, squareA, { defects })]), displayed))
    expect(result.polygons[0].defects).toEqual(defects)
  })

  it('sets the pixel scale from gsd_m_per_px of 0.075 as 13.33 pixels per metre', () => {
    const result = ok(parseGeoJson(collection([feature(1, squareA)], { gsd_m_per_px: 0.075 }), displayed))
    expect(result.pixelScale).toBeCloseTo(13.33, 2)
  })

  it('leaves the pixel scale alone when gsd_m_per_px is null', () => {
    const result = ok(parseGeoJson(collection([feature(1, squareA)], { gsd_m_per_px: null }), displayed))
    expect(result.pixelScale).toBeNull()
  })

  it('returns the polygons with a warning when the image width differs from the displayed image', () => {
    const result = ok(parseGeoJson(collection([feature(1, squareA)], { image_width: 512 }), displayed))
    expect(result.polygons).toHaveLength(1)
    expect(result.warning).toContain('512')
    expect(result.warning).toContain('1024')
  })

  it('rejects a file with no rooftop_meta', () => {
    const text = JSON.stringify({ type: 'FeatureCollection', features: [feature(1, squareA)] })
    const result = parseGeoJson(text, displayed)
    expect(result.ok).toBe(false)
    expect(!result.ok && result.message).toContain('rooftop_meta')
  })

  it('rejects a file whose features have no pixel_ring', () => {
    const bare = { type: 'Feature', properties: { id: 1 }, geometry: { type: 'Polygon', coordinates: [[[0, 0], [1, 0], [1, 1], [0, 0]]] } }
    const result = parseGeoJson(collection([bare]), displayed)
    expect(result.ok).toBe(false)
    expect(!result.ok && result.message).toContain('pixel_ring')
  })

  it('rejects text that is not JSON', () => {
    const result = parseGeoJson('this is { not json', displayed)
    expect(result.ok).toBe(false)
    expect(!result.ok && result.message).toContain('JSON')
  })

  it('skips a feature whose pixel_ring has two points and counts it', () => {
    const short = feature(2, [[0, 0], [5, 5]])
    const result = ok(parseGeoJson(collection([feature(1, squareA), short]), displayed))
    expect(result.polygons.map(p => p.id)).toEqual([1])
    expect(result.skipped).toBe(1)
  })

  it('loads a file with no roofs as an empty list', () => {
    const result = ok(parseGeoJson(collection([]), displayed))
    expect(result.polygons).toEqual([])
  })
})

describe('parseGeoJson defect shape', () => {
  it('keeps well-formed defects and drops a defects list with a malformed entry', () => {
    const good = [{ category: 'debris', severity: 'low', note: 'leaves' }]
    const result = ok(parseGeoJson(collection([
      feature(1, squareA, { defects: good }),
      feature(2, squareA, { defects: [null, { category: 'debris' }] })
    ]), displayed))
    expect(result.polygons[0].defects).toEqual(good)
    expect(result.polygons[1].defects).toBeUndefined()
  })
})
