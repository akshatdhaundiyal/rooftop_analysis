import { describe, it, expect } from 'vitest'
import { toGeoJson, toYoloLabels, toCoco } from '../app/utils/exporters'
import { parseGeoJson } from '../app/utils/geojson'
import type { Polygon } from '../app/utils/types'

const image = { name: 'patch_0001.png', width: 1024, height: 512 }

const square: Polygon = { id: 1, points: [[512, 128], [768, 128], [768, 384], [512, 384]], label: 'roof_1' }
const triangle: Polygon = { id: 2, points: [[0, 0], [10, 0], [0, 10]], label: 'roof_2' }

describe('toYoloLabels', () => {
  it('divides x by the image width and y by the image height', () => {
    expect(toYoloLabels([square], image)).toBe('0 0.500000 0.250000 0.750000 0.250000 0.750000 0.750000 0.500000 0.750000')
  })

  it('writes one line per roof, each starting with 0 and holding every vertex', () => {
    const lines = toYoloLabels([square, triangle], image).split('\n')
    expect(lines).toHaveLength(2)
    expect(lines[0].split(' ')).toHaveLength(1 + 2 * 4)
    expect(lines[1].split(' ')).toHaveLength(1 + 2 * 3)
    expect(lines.every(l => l.startsWith('0 '))).toBe(true)
  })
})

describe('toCoco', () => {
  it('reports the given image size and name, and each annotation area equals the shoelace area', () => {
    const coco = toCoco([square, triangle], image) as any
    expect(coco.images).toHaveLength(1)
    expect(coco.images[0].width).toBe(1024)
    expect(coco.images[0].height).toBe(512)
    expect(coco.images[0].file_name).toBe('patch_0001.png')
    expect(coco.annotations[0].area).toBe(256 * 256) // 65536
    expect(coco.annotations[1].area).toBe(50)
    expect(coco.info.url).toBeUndefined()
  })
})

describe('toGeoJson', () => {
  const full: Polygon[] = [
    { id: 7, points: [[10.5, 20], [60, 20], [60, 70.25], [10.5, 70.25]], label: 'roof_7', confidence: 0.82, defects: [{ category: 'debris', severity: 'low', note: 'leaves' }] },
    { id: 8, points: [[200, 100], [300, 100], [250, 180]], label: 'custom_roof' }
  ]

  it('exports a file that imports back to the same polygons', () => {
    const exported = JSON.stringify(toGeoJson(full, image))
    const result = parseGeoJson(exported, image)
    expect(result.ok).toBe(true)
    expect(result.ok && result.polygons).toEqual(full)
    expect(result.ok && result.warning).toBeNull()
  })

  it('writes the image name and size into rooftop_meta and closes each geometry ring', () => {
    const doc = toGeoJson(full, image) as any
    expect(doc.rooftop_meta.image_name).toBe('patch_0001.png')
    expect(doc.rooftop_meta.image_width).toBe(1024)
    expect(doc.rooftop_meta.image_height).toBe(512)
    expect(doc.rooftop_meta.georeferenced).toBe(false)
    const ring = doc.features[0].geometry.coordinates[0]
    expect(ring).toHaveLength(5)
    expect(ring[0]).toEqual(ring[4])
    expect(doc.features[0].properties.pixel_ring).toHaveLength(4)
    expect(doc.features[0].properties.area_px).toBeCloseTo(2487.375, 6) // 49.5 x 50.25
  })

  it('omits confidence for a roof with none and writes 0.82 for one that has it', () => {
    const doc = toGeoJson(full, image) as any
    expect(doc.features[0].properties.confidence).toBe(0.82)
    expect('confidence' in doc.features[1].properties).toBe(false)
    expect('defects' in doc.features[1].properties).toBe(false)
  })
})

describe('toYoloLabels clamping', () => {
  it('keeps coordinates in 0..1 for a vertex dragged outside the image', () => {
    const dragged: Polygon = { id: 3, points: [[-20, 100], [1100, 100], [500, 600]] }
    expect(toYoloLabels([dragged], image)).toBe('0 0.000000 0.195313 1.000000 0.195313 0.488281 1.000000')
  })
})
