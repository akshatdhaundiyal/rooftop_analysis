import type { Polygon, ImageInfo, ImageSize } from './types'
import { polygonArea } from './geometry'

// The dashboard has no georeference, so exported geometry sits on a fixed local anchor.
// Readers must place roofs from `pixel_ring`; `georeferenced` is false.
const ANCHOR_LON = -104.9903
const ANCHOR_LAT = 39.7392
const DEGREES_PER_PIXEL = 0.000002

const unitRange = (value: number) => Math.min(Math.max(value, 0), 1)

// GeoJSON in the schema the backend `predict` step writes, so a dashboard export can be imported again.
export function toGeoJson(polygons: Polygon[], image: ImageInfo) {
  const features = polygons.map((poly) => {
    const ring = poly.points.map(([x, y]) => [ANCHOR_LON + x * DEGREES_PER_PIXEL, ANCHOR_LAT - y * DEGREES_PER_PIXEL])
    const properties: Record<string, unknown> = {
      id: poly.id,
      label: poly.label || 'rooftop',
      area_px: polygonArea(poly.points),
      pixel_ring: poly.points
    }
    if (poly.confidence !== undefined) properties.confidence = poly.confidence
    if (poly.defects !== undefined) properties.defects = poly.defects
    return {
      type: 'Feature',
      properties,
      geometry: { type: 'Polygon', coordinates: [[...ring, ring[0]]] }
    }
  })

  return {
    type: 'FeatureCollection',
    rooftop_meta: {
      image_name: image.name,
      image_width: image.width,
      image_height: image.height,
      gsd_m_per_px: null,
      georeferenced: false,
      model_type: 'dashboard'
    },
    features
  }
}

// YOLOv8 instance segmentation labels: one line per roof, `0 x1 y1 x2 y2 ...`, normalised by the image size.
export function toYoloLabels(polygons: Polygon[], image: ImageSize): string {
  return polygons.map((poly) => {
    const coords = poly.points.map(([x, y]) => `${unitRange(x / image.width).toFixed(6)} ${unitRange(y / image.height).toFixed(6)}`)
    return `0 ${coords.join(' ')}`
  }).join('\n')
}

export function toCoco(polygons: Polygon[], image: ImageInfo) {
  return {
    info: {
      description: 'AIRS Rooftop Dataset Export',
      version: '1.0',
      year: new Date().getFullYear(),
      date_created: new Date().toISOString()
    },
    licenses: [],
    images: [
      {
        id: 1,
        width: image.width,
        height: image.height,
        file_name: image.name,
        license: 0,
        date_captured: ''
      }
    ],
    categories: [
      {
        id: 1,
        name: 'rooftop',
        supercategory: 'building'
      }
    ],
    annotations: polygons.map((poly, idx) => {
      const xs = poly.points.map(p => p[0])
      const ys = poly.points.map(p => p[1])
      const minX = Math.min(...xs), maxX = Math.max(...xs)
      const minY = Math.min(...ys), maxY = Math.max(...ys)

      // Flatten points for COCO segmentation format
      const segmentation = poly.points.flatMap(([x, y]) => [Math.round(x), Math.round(y)])

      return {
        id: idx + 1,
        image_id: 1,
        category_id: 1,
        segmentation: [segmentation],
        area: polygonArea(poly.points),
        bbox: [Math.round(minX), Math.round(minY), Math.round(maxX - minX), Math.round(maxY - minY)],
        iscrowd: 0
      }
    })
  }
}
