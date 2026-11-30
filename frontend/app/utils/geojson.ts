import type { Point, Polygon, ImageSize, Defect } from './types'

export type ImportResult =
  | { ok: true; polygons: Polygon[]; skipped: number; pixelScale: number | null; warning: string | null }
  | { ok: false; message: string }

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isPoint(value: unknown): value is Point {
  return Array.isArray(value) && value.length === 2 && Number.isFinite(value[0]) && Number.isFinite(value[1])
}

function isDefect(value: unknown): value is Defect {
  return isRecord(value) && typeof value.category === 'string'
    && (value.severity === undefined || typeof value.severity === 'string')
    && (value.note === undefined || typeof value.note === 'string')
}

// Reads a GeoJSON file written by the backend `predict` step (or by this dashboard's GeoJSON export).
// Roofs are placed from each feature's `pixel_ring`, never by inverting the geographic geometry.
export function parseGeoJson(text: string, displayed: ImageSize | null): ImportResult {
  let doc: unknown
  try {
    doc = JSON.parse(text)
  } catch {
    return { ok: false, message: 'This file is not valid JSON.' }
  }

  if (!isRecord(doc) || !isRecord(doc.rooftop_meta)) {
    return { ok: false, message: 'This file has no rooftop_meta, so it was not written by the rooftop pipeline.' }
  }
  const meta = doc.rooftop_meta
  const features = Array.isArray(doc.features) ? doc.features : []

  const rings = features.map(f => (isRecord(f) && isRecord(f.properties) ? f.properties.pixel_ring : undefined))
  if (features.length > 0 && !rings.some(r => Array.isArray(r))) {
    return { ok: false, message: 'No feature in this file has a pixel_ring, so the roofs cannot be placed on the image.' }
  }

  const polygons: Polygon[] = []
  let skipped = 0
  features.forEach((feature, index) => {
    const props = (feature as Record<string, unknown>).properties as Record<string, unknown>
    const ring = rings[index]
    if (!Array.isArray(ring) || ring.length < 3 || !ring.every(isPoint)) {
      skipped++
      return
    }
    const polygon: Polygon = {
      id: typeof props.id === 'number' && Number.isFinite(props.id) ? props.id : index + 1,
      points: ring.map(([x, y]) => [x, y] as Point)
    }
    if (typeof props.label === 'string') polygon.label = props.label
    if (typeof props.confidence === 'number' && Number.isFinite(props.confidence)) polygon.confidence = props.confidence
    if (Array.isArray(props.defects) && props.defects.every(isDefect)) polygon.defects = props.defects
    polygons.push(polygon)
  })

  const gsd = meta.gsd_m_per_px
  const pixelScale = typeof gsd === 'number' && gsd > 0 ? 1 / gsd : null

  let warning: string | null = null
  if (displayed && (meta.image_width !== displayed.width || meta.image_height !== displayed.height)) {
    warning = `This file was made for a ${meta.image_width} x ${meta.image_height} image but the displayed image is ${displayed.width} x ${displayed.height}, so roofs may not line up.`
  }

  return { ok: true, polygons, skipped, pixelScale, warning }
}
