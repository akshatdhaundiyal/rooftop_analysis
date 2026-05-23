<script setup lang="ts">
interface Polygon {
  id: number
  points: [number, number][]
  isPreset?: boolean
  label?: string
  areaScale?: number
}

const props = defineProps<{
  polygons: Polygon[]
}>()

// Helper: Download a string of text as a file
function downloadFile(content: string, filename: string, contentType: string) {
  const blob = new Blob([content], { type: contentType })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

// 1. Export GeoJSON
function exportGeoJSON() {
  // Let's assume an arbitrary local CRS centered around Denver, CO
  const baseLat = 39.7392
  const baseLon = -104.9903
  const scaleDegPerPixel = 0.000002 // Arbitrary geographic scale

  const features = props.polygons.map((poly) => {
    // Map image pixels to geographical lat/lon
    const geoPoints = poly.points.map(([x, y]) => {
      const lon = baseLon + x * scaleDegPerPixel
      const lat = baseLat - y * scaleDegPerPixel // Y-axis inverted in screen coords
      return [lon, lat]
    })
    
    // GeoJSON polygon must close by repeating the first point at the end
    if (geoPoints.length > 0) {
      geoPoints.push([...geoPoints[0]])
    }

    return {
      type: 'Feature',
      properties: {
        id: poly.id,
        label: poly.label || 'rooftop',
        confidence: 0.94,
        area_pixels: calculatePixelArea(poly.points).toFixed(0)
      },
      geometry: {
        type: 'Polygon',
        coordinates: [geoPoints]
      }
    }
  })

  const geojson = {
    type: 'FeatureCollection',
    features: features
  }

  downloadFile(JSON.stringify(geojson, null, 2), 'rooftop_boundaries.geojson', 'application/json')
}

// 2. Export YOLOv8 Labels
function exportYOLOLabels() {
  const imgWidth = 512
  const imgHeight = 512

  const lines = props.polygons.map((poly) => {
    if (poly.points.length === 0) return ''
    
    const xs = poly.points.map(p => p[0])
    const ys = poly.points.map(p => p[1])
    const minX = Math.min(...xs), maxX = Math.max(...xs)
    const minY = Math.min(...ys), maxY = Math.max(...ys)

    const xCenter = ((minX + maxX) / 2) / imgWidth
    const yCenter = ((minY + maxY) / 2) / imgHeight
    const width = (maxX - minX) / imgWidth
    const height = (maxY - minY) / imgHeight

    // Format: class_id (0 for rooftop) x_center y_center width height
    return `0 ${xCenter.toFixed(6)} ${yCenter.toFixed(6)} ${width.toFixed(6)} ${height.toFixed(6)}`
  }).filter(line => line !== '')

  downloadFile(lines.join('\n'), 'rooftop_yolo.txt', 'text/plain')
}

// 3. Export COCO JSON
function exportCOCOJSON() {
  const imgWidth = 512
  const imgHeight = 512

  const coco = {
    info: {
      description: 'AIRS Rooftop Dataset Export',
      url: 'https://github.com/chandru0503/airs-dataset-for-roof-top-detection-yolov8',
      version: '1.0',
      year: 2026,
      date_created: new Date().toISOString()
    },
    licenses: [],
    images: [
      {
        id: 1,
        width: imgWidth,
        height: imgHeight,
        file_name: 'rooftop_scene.png',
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
    annotations: props.polygons.map((poly, idx) => {
      const xs = poly.points.map(p => p[0])
      const ys = poly.points.map(p => p[1])
      const minX = Math.min(...xs), maxX = Math.max(...xs)
      const minY = Math.min(...ys), maxY = Math.max(...ys)
      
      const width = maxX - minX
      const height = maxY - minY
      const pixelArea = calculatePixelArea(poly.points)

      // Flatten points for COCO segmentation format
      const segmentation = poly.points.reduce((acc, [x, y]) => {
        acc.push(Math.round(x), Math.round(y))
        return acc
      }, [] as number[])

      return {
        id: idx + 1,
        image_id: 1,
        category_id: 1,
        segmentation: [segmentation],
        area: Math.round(pixelArea),
        bbox: [Math.round(minX), Math.round(minY), Math.round(width), Math.round(height)],
        iscrowd: 0
      }
    })
  }

  downloadFile(JSON.stringify(coco, null, 2), 'rooftop_coco.json', 'application/json')
}

// Helper: Shoelace Area
function calculatePixelArea(points: [number, number][]): number {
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
</script>

<template>
  <div class="glass-panel p-5">
    <h3 class="text-sm font-bold text-gradient mb-4 flex items-center gap-2">
      <span>Export Annotation Datasets</span>
    </h3>

    <p class="text-xs text-text-secondary mb-4">
      Export your verified rooftop polygons into industrial training and GIS formats:
    </p>

    <div class="flex flex-col gap-3">
      <button 
        class="btn btn-accent flex items-center justify-between" 
        :disabled="polygons.length === 0"
        @click="exportGeoJSON"
      >
        <span>Export GeoJSON (GIS Mapping)</span>
        <span class="text-[10px] bg-cyan-500/10 px-2 py-0.5 rounded border border-cyan-500/20 text-cyan-400">.geojson</span>
      </button>

      <button 
        class="btn btn-accent flex items-center justify-between" 
        :disabled="polygons.length === 0"
        @click="exportYOLOLabels"
      >
        <span>Export YOLOv8 BBox coordinates</span>
        <span class="text-[10px] bg-cyan-500/10 px-2 py-0.5 rounded border border-cyan-500/20 text-cyan-400">.txt</span>
      </button>

      <button 
        class="btn btn-accent flex items-center justify-between" 
        :disabled="polygons.length === 0"
        @click="exportCOCOJSON"
      >
        <span>Export COCO Segmentations</span>
        <span class="text-[10px] bg-cyan-500/10 px-2 py-0.5 rounded border border-cyan-500/20 text-cyan-400">.json</span>
      </button>
    </div>
  </div>
</template>

<style scoped>
.p-5 { padding: 1.25rem; }
.mb-4 { margin-bottom: 1rem; }
.flex { display: flex; }
.flex-col { flex-direction: column; }
.gap-3 { gap: 0.75rem; }
.items-center { align-items: center; }
.justify-between { justify-content: space-between; }
.text-xs { font-size: 0.75rem; }
.text-cyan-400 { color: var(--accent-cyan); }
.text-text-secondary { color: var(--text-secondary); }
</style>
