<script setup lang="ts">
import { ref } from 'vue'
import type { Polygon, ImageInfo } from '~/utils/types'
import { toGeoJson, toYoloLabels, toCoco } from '~/utils/exporters'
import { parseGeoJson } from '~/utils/geojson'

const props = defineProps<{
  polygons: Polygon[]
  imageInfo: ImageInfo | null
  isScanning: boolean
}>()

const emit = defineEmits<{
  (e: 'import-geojson', payload: { polygons: Polygon[]; pixelScale: number | null }): void
}>()

// Import a GeoJSON file written by the backend predict step
const importInput = ref<HTMLInputElement | null>(null)
const importMessage = ref('')
const importIsError = ref(false)

async function handleImport(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return
  const result = parseGeoJson(await file.text(), props.imageInfo)
  input.value = ''
  if (!result.ok) {
    importIsError.value = true
    importMessage.value = result.message
    return
  }
  importIsError.value = false
  const parts = [`Loaded ${result.polygons.length} roofs.`]
  if (result.skipped > 0) parts.push(`${result.skipped} skipped for having fewer than three points.`)
  if (result.warning) parts.push(result.warning)
  importMessage.value = parts.join(' ')
  emit('import-geojson', { polygons: result.polygons, pixelScale: result.pixelScale })
}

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

function exportGeoJSON() {
  if (!props.imageInfo) return
  downloadFile(JSON.stringify(toGeoJson(props.polygons, props.imageInfo), null, 2), 'rooftop_boundaries.geojson', 'application/json')
}

function exportYOLOLabels() {
  if (!props.imageInfo) return
  downloadFile(toYoloLabels(props.polygons, props.imageInfo), 'rooftop_yolo.txt', 'text/plain')
}

function exportCOCOJSON() {
  if (!props.imageInfo) return
  downloadFile(JSON.stringify(toCoco(props.polygons, props.imageInfo), null, 2), 'rooftop_coco.json', 'application/json')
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

    <div class="flex flex-col gap-3 mb-4">
      <button class="btn btn-secondary" :disabled="isScanning" @click="importInput?.click()">
        Import GeoJSON from backend
      </button>
      <input
        ref="importInput"
        type="file"
        accept=".geojson,.json,application/json"
        class="hidden"
        @change="handleImport"
      />
      <p v-if="importMessage" class="text-xs" :class="importIsError ? 'import-error' : 'text-text-secondary'">
        {{ importMessage }}
      </p>
    </div>

    <div class="flex flex-col gap-3">
      <button 
        class="btn btn-accent flex items-center justify-between" 
        :disabled="polygons.length === 0 || !imageInfo"
        @click="exportGeoJSON"
      >
        <span>Export GeoJSON (GIS Mapping)</span>
        <span class="text-[10px] bg-cyan-500/10 px-2 py-0.5 rounded border border-cyan-500/20 text-cyan-400">.geojson</span>
      </button>

      <button 
        class="btn btn-accent flex items-center justify-between" 
        :disabled="polygons.length === 0 || !imageInfo"
        @click="exportYOLOLabels"
      >
        <span>Export YOLOv8 Segmentation labels</span>
        <span class="text-[10px] bg-cyan-500/10 px-2 py-0.5 rounded border border-cyan-500/20 text-cyan-400">.txt</span>
      </button>

      <button 
        class="btn btn-accent flex items-center justify-between" 
        :disabled="polygons.length === 0 || !imageInfo"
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
.hidden { display: none; }
.import-error { color: #f43f5e; }
.text-cyan-400 { color: var(--accent-cyan); }
.text-text-secondary { color: var(--text-secondary); }
</style>
