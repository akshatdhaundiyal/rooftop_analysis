<script setup lang="ts">
import { ref, watch } from 'vue'
import SatelliteCanvas from './components/SatelliteCanvas.vue'
import MetricsPanel from './components/MetricsPanel.vue'
import ModelVisualizer from './components/ModelVisualizer.vue'
import ExportPanel from './components/ExportPanel.vue'
import type { Polygon, ImageInfo } from '~/utils/types'

// Preset assets URLs
const PRESETS = [
  { id: 'suburban', label: 'Suburban Scene', url: '/presets/suburban.png' },
  { id: 'urban', label: 'Urban District', url: '/presets/urban.png' },
  { id: 'industrial', label: 'Industrial Complex', url: '/presets/industrial.png' }
]

// State variables
const activeModel = ref<'unet' | 'yolo'>('unet')
const selectedPreset = ref(PRESETS[0])
const polygons = ref<Polygon[]>([])
const selectedPolygonId = ref<number | null>(null)
const pixelScale = ref(4.5) // pixels per metre
const imageInfo = ref<ImageInfo | null>(null)

// Scan progress indicator; the canvas runs detection when it completes
const isScanning = ref(false)
const scanProgress = ref(0)
const drawingMode = ref(false)
const activeLayer = ref<string | null>(null)

// Watch selection of preset
watch(selectedPreset, () => {
  polygons.value = []
  selectedPolygonId.value = null
  drawingMode.value = false
}, { immediate: true })

// Sweep the scan line over the image, then the canvas traces roofs from its pixels
function startDetectionScan() {
  if (isScanning.value) return
  
  isScanning.value = true
  scanProgress.value = 0
  polygons.value = []
  selectedPolygonId.value = null
  drawingMode.value = false
  
  const interval = setInterval(() => {
    scanProgress.value += 4
    if (scanProgress.value >= 100) {
      clearInterval(interval)
      isScanning.value = false
    }
  }, 80)
}

function handleDetected(detectedPolys: Polygon[]) {
  polygons.value = detectedPolys
}

function handleGeoJsonImport(payload: { polygons: Polygon[]; pixelScale: number | null }) {
  polygons.value = payload.polygons
  selectedPolygonId.value = null
  drawingMode.value = false
  if (payload.pixelScale !== null) pixelScale.value = payload.pixelScale
}

// Polygon interaction handlers
function deleteSelectedPolygon() {
  if (selectedPolygonId.value === null) return
  polygons.value = polygons.value.filter(p => p.id !== selectedPolygonId.value)
  selectedPolygonId.value = null
}

function clearAllPolygons() {
  polygons.value = []
  selectedPolygonId.value = null
}
</script>

<template>
  <div class="app-container">
    <!-- Header -->
    <header class="app-header">
      <div class="header-container">
        <div class="logo">
          <span class="text-xl">🛰️</span>
          <span>ROOFTOP BOUNDARY ANALYSER</span>
        </div>
        
        <div class="flex items-center gap-6">
          <!-- Preset Selector -->
          <div class="flex items-center gap-2">
            <span class="text-xs text-text-secondary font-bold">Preset Scene:</span>
            <div class="flex bg-slate-900/60 p-1 rounded-xl border border-border-color">
              <button 
                v-for="p in PRESETS" 
                :key="p.id"
                class="preset-tab"
                :class="{ active: selectedPreset.id === p.id }"
                @click="selectedPreset = p"
              >
                {{ p.label }}
              </button>
            </div>
          </div>
          
          <!-- Model Selection Switch -->
          <div class="flex items-center gap-2">
            <span class="text-xs text-text-secondary font-bold">AI Model:</span>
            <div class="flex bg-slate-900/60 p-1 rounded-xl border border-border-color">
              <button 
                class="model-tab"
                :class="{ active: activeModel === 'unet' }"
                @click="activeModel = 'unet'"
              >
                U-Net Seg
              </button>
              <button 
                class="model-tab"
                :class="{ active: activeModel === 'yolo' }"
                @click="activeModel = 'yolo'"
              >
                YOLOv8 Instance
              </button>
            </div>
          </div>
        </div>
      </div>
    </header>

    <!-- Main Dashboard -->
    <main class="dashboard-grid">
      <!-- Left Panel: Viewport -->
      <div class="flex flex-col gap-5">
        <SatelliteCanvas 
          :preset-image="selectedPreset.url"
          :active-model="activeModel"
          :scan-progress="scanProgress"
          :is-scanning="isScanning"
          :drawing-mode="drawingMode"
          :polygons="polygons"
          :selected-polygon-id="selectedPolygonId"
          :active-layer="activeLayer"
          @update:polygons="polygons = $event"
          @select-polygon="selectedPolygonId = $event"
          @detected="handleDetected"
          @image-loaded="imageInfo = $event"
        />

        <!-- Controls Toolbar -->
        <div class="glass-panel p-4 flex items-center justify-between">
          <div class="flex items-center gap-3">
            <button 
              class="btn btn-primary" 
              :disabled="isScanning"
              @click="startDetectionScan"
            >
              <span>{{ isScanning ? 'Analysing... ' + scanProgress + '%' : 'Run AI Boundary Detection' }}</span>
            </button>

            <button 
              class="btn"
              :class="drawingMode ? 'btn-accent' : 'btn-secondary'"
              :disabled="isScanning"
              @click="drawingMode = !drawingMode"
            >
              {{ drawingMode ? 'Drawing... Double Click to Close' : 'Manual Digitizer (Draw Roof)' }}
            </button>
          </div>

          <div class="flex items-center gap-3">
            <button 
              class="btn btn-secondary" 
              :disabled="selectedPolygonId === null"
              @click="deleteSelectedPolygon"
            >
              Delete Selected
            </button>
            <button 
              class="btn btn-secondary" 
              :disabled="polygons.length === 0"
              @click="clearAllPolygons"
            >
              Clear All
            </button>
          </div>
        </div>

        <!-- Layer Visualizer -->
        <ModelVisualizer 
          :active-model="activeModel"
          v-model:active-layer="activeLayer"
        />
      </div>

      <!-- Right Panel: Sidebar Analytics -->
      <div class="flex flex-col gap-6">
        <MetricsPanel 
          :polygons="polygons"
          :selected-polygon-id="selectedPolygonId"
          v-model:pixel-scale="pixelScale"
        />

        <ExportPanel 
          :polygons="polygons"
          :image-info="imageInfo"
          :is-scanning="isScanning"
          @import-geojson="handleGeoJsonImport"
        />
      </div>
    </main>
    
    <footer class="app-footer text-center p-6 text-xs text-text-muted border-t border-border-color mt-12">
      Rooftop boundary segmentations and solar estimations are models for training and educational demonstration. Inspired by Kaggle AIRS.
    </footer>
  </div>
</template>

<style scoped>
.app-container {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

.flex { display: flex; }
.flex-col { flex-direction: column; }
.items-center { align-items: center; }
.justify-between { justify-content: space-between; }
.gap-2 { gap: 0.5rem; }
.gap-3 { gap: 0.75rem; }
.gap-5 { gap: 1.25rem; }
.gap-6 { gap: 1.5rem; }
.p-1 { padding: 0.25rem; }
.p-4 { padding: 1rem; }
.p-6 { padding: 1.5rem; }
.mt-12 { margin-top: 3rem; }
.rounded-xl { border-radius: 12px; }
.text-center { text-align: center; }
.text-xl { font-size: 1.25rem; }
.text-xs { font-size: 0.75rem; }
.text-text-secondary { color: var(--text-secondary); }
.text-text-muted { color: var(--text-muted); }
.border-t { border-top: 1px solid var(--border-color); }

.preset-tab, .model-tab {
  background: transparent;
  border: none;
  padding: 0.375rem 0.875rem;
  border-radius: 8px;
  font-family: var(--font-sans);
  font-weight: 600;
  font-size: 0.75rem;
  color: var(--text-secondary);
  cursor: pointer;
  transition: all 0.2s;
}

.preset-tab:hover, .model-tab:hover {
  color: var(--text-primary);
}

.preset-tab.active, .model-tab.active {
  background: var(--accent-cyan);
  color: var(--bg-primary);
  box-shadow: 0 0 10px rgba(6, 182, 212, 0.4);
}
</style>
