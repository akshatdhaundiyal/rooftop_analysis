<script setup lang="ts">
import { ref, computed } from 'vue'
import type { Polygon } from '~/utils/types'
import { polygonArea } from '~/utils/geometry'

const props = defineProps<{
  polygons: Polygon[]
  selectedPolygonId: number | null
}>()

// Parameters (User adjustable)
const gsdScale = defineModel<number>('pixelScale', { required: true }) // pixels per meter
const solarEfficiency = ref(20) // %
const solarRadiation = ref(1150) // kWh/m^2/year
const carbonCoefficient = ref(0.42) // kg CO2 saved per kWh

// Convert pixel area to square meters
function convertToSquareMeters(pixelArea: number): number {
  // Area proportional to scale squared
  return pixelArea / (gsdScale.value * gsdScale.value)
}

// Computeds for all roofs
const totalPixelArea = computed(() => {
  return props.polygons.reduce((sum, poly) => sum + polygonArea(poly.points), 0)
})

const totalAreaM2 = computed(() => {
  return convertToSquareMeters(totalPixelArea.value)
})

const totalUsableAreaM2 = computed(() => {
  return totalAreaM2.value * 0.8 // 80% is usable for solar panel layout
})

const estimatedPanelsCount = computed(() => {
  // Standard solar panel is approx 1.7 m^2
  return Math.floor(totalUsableAreaM2.value / 1.7)
})

const annualEnergyYieldKwh = computed(() => {
  // Output = Area * Solar Radiation * Efficiency * PR (Performance Ratio, typically 75%)
  return totalUsableAreaM2.value * solarRadiation.value * (solarEfficiency.value / 100) * 0.75
})

const roofsWithDefects = computed(() => {
  return props.polygons.filter(p => p.defects?.some(d => d.category !== 'none')).length
})

const carbonOffsetTons = computed(() => {
  // CO2 offset = Yield in kWh * kg CO2 saved per kWh / 1000 to get Metric Tons
  return (annualEnergyYieldKwh.value * carbonCoefficient.value) / 1000
})

// Computeds for selected roof
const selectedPolygon = computed(() => {
  return props.polygons.find(p => p.id === props.selectedPolygonId) || null
})

const selectedAreaM2 = computed(() => {
  if (!selectedPolygon.value) return 0
  const pixelArea = polygonArea(selectedPolygon.value.points)
  return convertToSquareMeters(pixelArea)
})
</script>

<template>
  <div class="sidebar-panel">
    <!-- Active Parameters Panel -->
    <div class="glass-panel p-5">
      <h3 class="text-sm font-bold text-gradient mb-4 flex items-center gap-2">
        <span>Analytics Calibration</span>
      </h3>
      
      <div class="slider-group">
        <div class="slider-header">
          <span>Pixel Scale (px/m)</span>
          <span class="text-cyan-400 font-bold">{{ gsdScale.toFixed(1) }} px/m</span>
        </div>
        <input 
          v-model.number="gsdScale" 
          type="range" 
          min="1" 
          max="15" 
          step="0.1" 
          class="custom-slider" 
        />
      </div>

      <div class="slider-group">
        <div class="slider-header">
          <span>Solar Panel Efficiency</span>
          <span class="text-cyan-400 font-bold">{{ solarEfficiency }}%</span>
        </div>
        <input 
          v-model.number="solarEfficiency" 
          type="range" 
          min="12" 
          max="26" 
          step="1" 
          class="custom-slider" 
        />
      </div>

      <div class="slider-group">
        <div class="slider-header">
          <span>Annual Solar Radiation</span>
          <span class="text-cyan-400 font-bold">{{ solarRadiation }} kWh/m²</span>
        </div>
        <input 
          v-model.number="solarRadiation" 
          type="range" 
          min="800" 
          max="2200" 
          step="50" 
          class="custom-slider" 
        />
      </div>

      <div class="slider-group">
        <div class="slider-header">
          <span>CO₂ Offset Coefficient</span>
          <span class="text-cyan-400 font-bold">{{ carbonCoefficient.toFixed(2) }} kg/kWh</span>
        </div>
        <input 
          v-model.number="carbonCoefficient" 
          type="range" 
          min="0.1" 
          max="0.9" 
          step="0.01" 
          class="custom-slider" 
        />
      </div>
    </div>

    <!-- Spatial Analytics Metrics -->
    <div class="glass-panel p-5">
      <h3 class="text-sm font-bold text-gradient mb-4 flex items-center gap-2">
        <span>Rooftop Spatial Statistics</span>
      </h3>

      <div class="metrics-grid">
        <div class="metric-card">
          <span class="metric-value">{{ polygons.length }}</span>
          <span class="metric-label">Detected Roofs</span>
        </div>
        <div class="metric-card">
          <span class="metric-value">{{ totalAreaM2.toFixed(1) }} m²</span>
          <span class="metric-label">Total Roof Area</span>
        </div>
        <div class="metric-card">
          <span class="metric-value">{{ estimatedPanelsCount }}</span>
          <span class="metric-label">Max Solar Panels</span>
        </div>
        <div class="metric-card">
          <span class="metric-value">{{ (annualEnergyYieldKwh / 1000).toFixed(1) }} MWh</span>
          <span class="metric-label">Annual Yield</span>
        </div>
        <div class="metric-card">
          <span class="metric-value">{{ roofsWithDefects }}</span>
          <span class="metric-label">Roofs With Defects</span>
        </div>
      </div>

      <!-- Carbon Offset Visualizer -->
      <div class="carbon-offset-metric mt-4 p-4 rounded-xl bg-emerald-500/5 border border-emerald-500/10 flex items-center justify-between">
        <div>
          <span class="block text-[10px] text-emerald-400 font-bold uppercase tracking-wider">CO₂ Offset Reduction</span>
          <span class="text-xl font-bold font-display text-emerald-400">{{ carbonOffsetTons.toFixed(2) }} Metric Tons</span>
        </div>
        <div class="text-xs text-right text-text-secondary">
          Equivalent to<br />
          <span class="text-emerald-400 font-bold">{{ Math.floor(carbonOffsetTons * 16.5) }} trees</span> planted!
        </div>
      </div>

      <!-- Selected Roof Segment Panel -->
      <div v-if="selectedPolygon" class="selected-roof-panel mt-4 p-4 rounded-xl bg-cyan-500/5 border border-cyan-500/10">
        <h4 class="text-xs font-bold text-cyan-400 uppercase tracking-wider mb-2">Selected Segment Info</h4>
        <div class="flex justify-between text-xs mb-1">
          <span class="text-text-secondary">Label ID:</span>
          <span class="font-bold text-text-primary">{{ selectedPolygon.label || 'custom_roof_' + selectedPolygon.id.toString().slice(-4) }}</span>
        </div>
        <div class="flex justify-between text-xs mb-1">
          <span class="text-text-secondary">Area ($m^2$):</span>
          <span class="font-bold text-text-primary">{{ selectedAreaM2.toFixed(1) }} m²</span>
        </div>
        <div class="flex justify-between text-xs mb-1">
          <span class="text-text-secondary">Solar Capacity:</span>
          <span class="font-bold text-text-primary">{{ Math.floor(selectedAreaM2 * 0.8 / 1.7) }} Panels</span>
        </div>
        <div v-if="selectedPolygon.confidence !== undefined" class="flex justify-between text-xs mb-1">
          <span class="text-text-secondary">Confidence:</span>
          <span class="font-bold text-text-primary">{{ Math.round(selectedPolygon.confidence * 100) }}%</span>
        </div>
        <div v-if="selectedPolygon.defects" class="text-xs">
          <span class="text-text-secondary">Defects:</span>
          <ul class="defect-list">
            <li v-for="(d, i) in selectedPolygon.defects" :key="i" :title="d.note">
              <span class="font-bold text-text-primary">{{ d.category.replace(/_/g, ' ') }}</span>
              <span v-if="d.severity" class="text-text-secondary"> ({{ d.severity }})</span>
            </li>
          </ul>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.sidebar-panel { display: flex; flex-direction: column; gap: 1.5rem; }
.p-5 { padding: 1.25rem; }
.p-4 { padding: 1rem; }
.mb-4 { margin-bottom: 1rem; }
.mb-2 { margin-bottom: 0.5rem; }
.mt-4 { margin-top: 1rem; }
.flex { display: flex; }
.items-center { align-items: center; }
.justify-between { justify-content: space-between; }
.gap-2 { gap: 0.5rem; }
.rounded-xl { border-radius: 12px; }
.block { display: block; }
.text-xs { font-size: 0.75rem; }
.font-bold { font-weight: 700; }
.text-right { text-align: right; }
.text-emerald-400 { color: var(--accent-emerald); }
.bg-emerald-500\/5 { background-color: rgba(16, 185, 129, 0.05); }
.border-emerald-500\/10 { border-color: rgba(16, 185, 129, 0.1); }
.bg-cyan-500\/5 { background-color: rgba(6, 182, 212, 0.05); }
.border-cyan-500\/10 { border-color: rgba(6, 182, 212, 0.1); }
.text-cyan-400 { color: var(--accent-cyan); }
.text-text-secondary { color: var(--text-secondary); }
.text-text-primary { color: var(--text-primary); }
.defect-list { margin: 0.25rem 0 0; padding-left: 1rem; list-style: disc; }
</style>
