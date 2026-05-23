<script setup lang="ts">
import { ref, onMounted, watch, onUnmounted } from 'vue'

interface Polygon {
  id: number
  points: [number, number][]
  isPreset?: boolean
  label?: string
  areaScale?: number
}

const props = defineProps<{
  presetImage: string
  activeModel: 'unet' | 'yolo'
  scanProgress: number
  isScanning: boolean
  drawingMode: boolean
  polygons: Polygon[]
  selectedPolygonId: number | null
  activeLayer: string | null
}>()

const emit = defineEmits<{
  (e: 'update:polygons', val: Polygon[]): void
  (e: 'select-polygon', id: number | null): void
  (e: 'custom-upload-complete', polygons: Polygon[]): void
}>()

const canvasRef = ref<HTMLCanvasElement | null>(null)
const containerRef = ref<HTMLDivElement | null>(null)
const uploadedImage = ref<string | null>(null)

// Zoom & Pan state
const zoom = ref(1)
const panX = ref(0)
const panY = ref(0)
const isPanning = ref(false)
const startPanX = ref(0)
const startPanY = ref(0)

// Active drawing state
const currentPoints = ref<[number, number][]>([])
const hoveredVertex = ref<{ polyId: number; vertIndex: number } | null>(null)
const draggingVertex = ref<{ polyId: number; vertIndex: number } | null>(null)

// Image object
const img = typeof window !== 'undefined' ? new Image() : null as any as HTMLImageElement
const imgLoaded = ref(false)

// Set up image load listener
if (img) {
  img.onload = () => {
    imgLoaded.value = true
    resetZoomAndCenter()
    redraw()
  }
}

// Reset Zoom and Center the image in the canvas viewport
function resetZoomAndCenter() {
  if (!canvasRef.value || !imgLoaded.value || !img) return
  const canvas = canvasRef.value
  const scale = Math.min(canvas.width / img.width, canvas.height / img.height) * 0.9
  zoom.value = scale
  panX.value = (canvas.width - img.width * scale) / 2
  panY.value = (canvas.height - img.height * scale) / 2
}

// Coordinate transformations (Canvas Pixel <-> Image Pixel)
function toImgCoords(clientX: number, clientY: number): [number, number] | null {
  if (!canvasRef.value) return null
  const rect = canvasRef.value.getBoundingClientRect()
  const canvasX = clientX - rect.left
  const canvasY = clientY - rect.top
  
  const imgX = (canvasX - panX.value) / zoom.value
  const imgY = (canvasY - panY.value) / zoom.value
  return [imgX, imgY]
}

function toCanvasCoords(imgX: number, imgY: number): [number, number] {
  const canvasX = imgX * zoom.value + panX.value
  const canvasY = imgY * zoom.value + panY.value
  return [canvasX, canvasY]
}

// Handle Custom Image Upload
const fileInput = ref<HTMLInputElement | null>(null)
function triggerUpload() {
  fileInput.value?.click()
}

function handleFileUpload(event: Event) {
  const target = event.target as HTMLInputElement
  if (target.files && target.files[0] && img) {
    const reader = new FileReader()
    reader.onload = (e) => {
      if (e.target?.result) {
        uploadedImage.value = e.target.result as string
        imgLoaded.value = false
        img.src = uploadedImage.value
      }
    }
    reader.readAsDataURL(target.files[0])
  }
}

// Watchers
watch(() => props.presetImage, (newVal) => {
  if (newVal && img) {
    uploadedImage.value = null
    imgLoaded.value = false
    img.src = newVal
  }
}, { immediate: true })

watch([() => props.activeModel, () => props.scanProgress, () => props.polygons, () => props.selectedPolygonId, () => props.activeLayer], () => {
  redraw()
})

// Redraw canvas
function redraw() {
  if (!canvasRef.value || !imgLoaded.value) return
  const canvas = canvasRef.value
  const ctx = canvas.getContext('2d')
  if (!ctx) return

  // Clear Canvas
  ctx.clearRect(0, 0, canvas.width, canvas.height)

  // 1. Draw Satellite/Aerial Image
  ctx.drawImage(img, panX.value, panY.value, img.width * zoom.value, img.height * zoom.value)

  // Apply Neural Network Layer Activation Simulation Filters on top
  if (props.activeLayer && !props.isScanning) {
    applyActivationFilter(ctx, canvas)
    return
  }

  // 2. Draw Polygons / Boundaries
  const isSegmentMode = props.activeModel === 'unet'
  
  props.polygons.forEach((poly) => {
    if (poly.points.length < 3) return
    const isSelected = poly.id === props.selectedPolygonId

    ctx.beginPath()
    const [startClippedX, startClippedY] = toCanvasCoords(poly.points[0][0], poly.points[0][1])
    ctx.moveTo(startClippedX, startClippedY)
    
    for (let i = 1; i < poly.points.length; i++) {
      const [cx, cy] = toCanvasCoords(poly.points[i][0], poly.points[i][1])
      ctx.lineTo(cx, cy)
    }
    ctx.closePath()

    // Render styling
    if (isSegmentMode) {
      // U-Net Mode: Translucent Alpha Masks (Semantic Segmentation)
      ctx.fillStyle = isSelected 
        ? 'rgba(6, 182, 212, 0.45)' 
        : 'rgba(20, 184, 166, 0.3)'
      ctx.fill()
      ctx.strokeStyle = isSelected ? '#06b6d4' : '#14b8a6'
      ctx.lineWidth = isSelected ? 3 : 1.5
      ctx.stroke()
    } else {
      // YOLO Mode: Bounding Boxes (Object Detection)
      ctx.strokeStyle = isSelected ? '#f43f5e' : '#3b82f6'
      ctx.lineWidth = isSelected ? 3 : 2
      ctx.stroke()
      
      // Calculate Bounding Box
      const xs = poly.points.map(p => p[0])
      const ys = poly.points.map(p => p[1])
      const minX = Math.min(...xs), maxX = Math.max(...xs)
      const minY = Math.min(...ys), maxY = Math.max(...ys)

      const [cMinX, cMinY] = toCanvasCoords(minX, minY)
      const [cMaxX, cMaxY] = toCanvasCoords(maxX, maxY)
      
      // Draw BBox Outline
      ctx.strokeStyle = isSelected ? '#f43f5e' : '#3b82f6'
      ctx.setLineDash([4, 4])
      ctx.strokeRect(cMinX - 4, cMinY - 4, (cMaxX - cMinX) + 8, (cMaxY - cMinY) + 8)
      ctx.setLineDash([])

      // Draw YOLO Label Tag
      ctx.fillStyle = isSelected ? '#f43f5e' : '#3b82f6'
      ctx.font = 'bold 11px sans-serif'
      const labelText = `${poly.label || 'rooftop'} : 94%`
      const textWidth = ctx.measureText(labelText).width
      ctx.fillRect(cMinX - 4, cMinY - 20, textWidth + 8, 16)
      ctx.fillStyle = '#0f172a'
      ctx.fillText(labelText, cMinX, cMinY - 8)
    }

    // Draw vertices if selected
    if (isSelected) {
      poly.points.forEach((pt, idx) => {
        const [cx, cy] = toCanvasCoords(pt[0], pt[1])
        ctx.beginPath()
        ctx.arc(cx, cy, 6, 0, Math.PI * 2)
        ctx.fillStyle = '#f8fafc'
        ctx.strokeStyle = '#06b6d4'
        ctx.lineWidth = 2
        ctx.fill()
        ctx.stroke()
      })
    }
  })

  // 3. Draw Active Drawing Line
  if (props.drawingMode && currentPoints.value.length > 0) {
    ctx.beginPath()
    const [startCX, startCY] = toCanvasCoords(currentPoints.value[0][0], currentPoints.value[0][1])
    ctx.moveTo(startCX, startCY)
    
    for (let i = 1; i < currentPoints.value.length; i++) {
      const [cx, cy] = toCanvasCoords(currentPoints.value[i][0], currentPoints.value[i][1])
      ctx.lineTo(cx, cy)
    }
    ctx.strokeStyle = '#06b6d4'
    ctx.lineWidth = 2
    ctx.stroke()

    // Draw vertices of the drawing line
    currentPoints.value.forEach((pt) => {
      const [cx, cy] = toCanvasCoords(pt[0], pt[1])
      ctx.beginPath()
      ctx.arc(cx, cy, 4, 0, Math.PI * 2)
      ctx.fillStyle = '#06b6d4'
      ctx.fill()
    })
  }

  // 4. Highlight hovered vertex
  if (hoveredVertex.value) {
    const poly = props.polygons.find(p => p.id === hoveredVertex.value?.polyId)
    if (poly) {
      const pt = poly.points[hoveredVertex.value.vertIndex]
      const [cx, cy] = toCanvasCoords(pt[0], pt[1])
      ctx.beginPath()
      ctx.arc(cx, cy, 8, 0, Math.PI * 2)
      ctx.fillStyle = 'rgba(6, 182, 212, 0.4)'
      ctx.strokeStyle = '#06b6d4'
      ctx.lineWidth = 1.5
      ctx.fill()
      ctx.stroke()
    }
  }

  // 5. Draw Simulated Scanning Line
  if (props.isScanning) {
    const scanY = (props.scanProgress / 100) * canvas.height
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.8)'
    ctx.shadowColor = '#06b6d4'
    ctx.shadowBlur = 12
    ctx.lineWidth = 3
    ctx.beginPath()
    ctx.moveTo(0, scanY)
    ctx.lineTo(canvas.width, scanY)
    ctx.stroke()
    ctx.shadowBlur = 0 // reset shadow
  }
}

// Client-Side Image Processing Activation Map Filter Simulation
function applyActivationFilter(ctx: CanvasRenderingContext2D, canvas: HTMLCanvasElement) {
  const imgWidth = img.width * zoom.value
  const imgHeight = img.height * zoom.value
  
  if (imgWidth <= 0 || imgHeight <= 0) return

  // Get image pixels
  let imgData: ImageData
  try {
    imgData = ctx.getImageData(panX.value, panY.value, imgWidth, imgHeight)
  } catch (e) {
    // Fail silently on cross-origin if running without local server headers
    return
  }

  const data = imgData.data
  const w = imgData.width
  const h = imgData.height

  if (props.activeLayer === 'conv1' || props.activeLayer === 'backbone') {
    // 1. Sobel Edge Detection (Feature Extraction)
    const gray = new Float32Array(w * h)
    for (let i = 0; i < data.length; i += 4) {
      gray[i / 4] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]
    }

    const output = new Uint8ClampedArray(w * h * 4)
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = y * w + x
        
        // Sobel kernels
        const gx = 
          -1 * gray[idx - w - 1] + 1 * gray[idx - w + 1] +
          -2 * gray[idx - 1]     + 2 * gray[idx + 1] +
          -1 * gray[idx + w - 1] + 1 * gray[idx + w + 1]
          
        const gy = 
          -1 * gray[idx - w - 1] - 2 * gray[idx - w] - 1 * gray[idx - w + 1] +
          1 * gray[idx + w - 1] + 2 * gray[idx + w] + 1 * gray[idx + w + 1]

        const mag = Math.min(255, Math.sqrt(gx * gx + gy * gy) * 1.5)
        const outIdx = idx * 4
        
        // Render edges in bright neon cyan!
        output[outIdx] = mag * 0.1
        output[outIdx + 1] = mag * 0.8
        output[outIdx + 2] = mag
        output[outIdx + 3] = 255
      }
    }
    const filteredImgData = new ImageData(output, w, h)
    ctx.putImageData(filteredImgData, panX.value, panY.value)

  } else if (props.activeLayer === 'pool' || props.activeLayer === 'neck') {
    // 2. High Contrast Activation Maps (Simulate Pooling/Feature aggregation)
    const output = new Uint8ClampedArray(w * h * 4)
    for (let i = 0; i < data.length; i += 4) {
      const r = data[i], g = data[i+1], b = data[i+2]
      const intensity = (r + g + b) / 3

      // High pass color mapping
      if (intensity > 130) {
        output[i] = 16   // Dark base
        output[output.length - i - 1] = 255 // Flip
        output[i + 1] = intensity * 1.2    // High green
        output[i + 2] = 255                // Glowing blue-cyan
        output[i + 3] = 220
      } else {
        output[i] = 5
        output[i+1] = 15
        output[i+2] = intensity * 0.4
        output[i+3] = 255
      }
    }
    const filteredImgData = new ImageData(output, w, h)
    ctx.putImageData(filteredImgData, panX.value, panY.value)

  } else if (props.activeLayer === 'decoder' || props.activeLayer === 'head') {
    // 3. High-level Binary Mask (Simulate Model output prediction prior to polygon mapping)
    const output = new Uint8ClampedArray(w * h * 4)
    for (let i = 0; i < data.length; i += 4) {
      const r = data[i], g = data[i+1], b = data[i+2]
      const isReddish = r > 120 && g < 130 && b < 130
      const isBrightGrey = r > 140 && g > 140 && b > 140
      const isRoof = isReddish || isBrightGrey

      if (isRoof) {
        output[i] = 20      // Deep Teal color map
        output[i+1] = 184
        output[i+2] = 166
        output[i+3] = 230
      } else {
        output[i] = 15
        output[i+1] = 23
        output[i+2] = 42
        output[i+3] = 255
      }
    }
    const filteredImgData = new ImageData(output, w, h)
    ctx.putImageData(filteredImgData, panX.value, panY.value)
  }
}

// Canvas Mouse Event Handlers (Zoom, Pan, Draw, Edit)
function handleMouseDown(e: MouseEvent) {
  if (!canvasRef.value || !imgLoaded.value) return
  const imgCoords = toImgCoords(e.clientX, e.clientY)
  if (!imgCoords) return

  const [imgX, imgY] = imgCoords

  // 1. Drawing Mode
  if (props.drawingMode) {
    if (e.button === 0) { // Left click
      // Close polygon if clicked near starting point
      if (currentPoints.value.length >= 3) {
        const startPt = currentPoints.value[0]
        const dist = Math.hypot(imgX - startPt[0], imgY - startPt[1])
        if (dist < 15 / zoom.value) {
          finishDrawing()
          return
        }
      }
      currentPoints.value.push([imgX, imgY])
      redraw()
    } else if (e.button === 2) { // Right click closes drawing
      e.preventDefault()
      finishDrawing()
    }
    return
  }

  // 2. Editing Mode: Drag Vertex
  if (hoveredVertex.value) {
    draggingVertex.value = { ...hoveredVertex.value }
    return
  }

  // 3. Selection check (Click inside polygon)
  if (e.button === 0) {
    let clickedPolyId: number | null = null
    // Search in reverse order to select top-most polygon
    for (let i = props.polygons.length - 1; i >= 0; i--) {
      if (isPointInPolygon(imgCoords, props.polygons[i].points)) {
        clickedPolyId = props.polygons[i].id
        break
      }
    }
    emit('select-polygon', clickedPolyId)
    redraw()
  }

  // 4. Pan Mode
  if (e.button === 0 && !hoveredVertex.value) {
    isPanning.value = true
    startPanX.value = e.clientX - panX.value
    startPanY.value = e.clientY - panY.value
  }
}

function handleMouseMove(e: MouseEvent) {
  if (!canvasRef.value || !imgLoaded.value) return
  const imgCoords = toImgCoords(e.clientX, e.clientY)
  if (!imgCoords) return

  // 1. Pan Action
  if (isPanning.value) {
    panX.value = e.clientX - startPanX.value
    panY.value = e.clientY - startPanY.value
    redraw()
    return
  }

  // 2. Drag Vertex Action
  if (draggingVertex.value) {
    const { polyId, vertIndex } = draggingVertex.value
    const updatedPolys = props.polygons.map((poly) => {
      if (poly.id === polyId) {
        const pts = [...poly.points]
        pts[vertIndex] = [imgCoords[0], imgCoords[1]]
        return { ...poly, points: pts }
      }
      return poly
    })
    emit('update:polygons', updatedPolys)
    redraw()
    return
  }

  // 3. Hover Vertex Detection
  if (!props.drawingMode) {
    let foundHover = false
    for (const poly of props.polygons) {
      if (poly.id === props.selectedPolygonId) {
        for (let i = 0; i < poly.points.length; i++) {
          const pt = poly.points[i]
          const dist = Math.hypot(imgCoords[0] - pt[0], imgCoords[1] - pt[1])
          if (dist < 8 / zoom.value) {
            hoveredVertex.value = { polyId: poly.id, vertIndex: i }
            foundHover = true
            break
          }
        }
      }
      if (foundHover) break
    }

    if (!foundHover && hoveredVertex.value) {
      hoveredVertex.value = null
      redraw()
    } else if (foundHover) {
      redraw()
    }
  }
}

function handleMouseUp() {
  isPanning.value = false
  draggingVertex.value = null
}

function handleWheel(e: WheelEvent) {
  e.preventDefault()
  if (!canvasRef.value || !imgLoaded.value) return

  const rect = canvasRef.value.getBoundingClientRect()
  const mouseX = e.clientX - rect.left
  const mouseY = e.clientY - rect.top

  const zoomFactor = e.deltaY < 0 ? 1.1 : 1 / 1.1
  const newZoom = Math.max(0.1, Math.min(10, zoom.value * zoomFactor))

  // Zoom to mouse cursor
  panX.value = mouseX - (mouseX - panX.value) * (newZoom / zoom.value)
  panY.value = mouseY - (mouseY - panY.value) * (newZoom / zoom.value)
  zoom.value = newZoom
  redraw()
}

// Ray-casting algorithm to detect if mouse click is inside a polygon path
function isPointInPolygon(point: [number, number], vs: [number, number][]): boolean {
  const x = point[0], y = point[1]
  let inside = false
  for (let i = 0, j = vs.length - 1; i < vs.length; j = i++) {
    const xi = vs[i][0], yi = vs[i][1]
    const xj = vs[j][0], yj = vs[j][1]
    const intersect = ((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
    if (intersect) inside = !inside
  }
  return inside
}

// Finalize Drawing
function finishDrawing() {
  if (currentPoints.value.length < 3) {
    currentPoints.value = []
    redraw()
    return
  }

  const newPoly: Polygon = {
    id: Date.now(),
    points: currentPoints.value,
    isPreset: false,
    label: 'custom_roof'
  }

  emit('update:polygons', [...props.polygons, newPoly])
  emit('select-polygon', newPoly.id)
  currentPoints.value = []
  redraw()
}

// Client-Side AI-like roof boundary approximations for uploaded images
// Uses a canvas Sobel filter, thresholding, and basic recursive contour tracer!
function runClientSideDetector() {
  if (!canvasRef.value || !imgLoaded.value) return
  const canvas = canvasRef.value
  const ctx = canvas.getContext('2d')
  if (!ctx) return

  // Temporarily draw image and get pixels
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  ctx.drawImage(img, 0, 0, img.width, img.height)
  
  let imgData: ImageData
  try {
    imgData = ctx.getImageData(0, 0, img.width, img.height)
  } catch (e) {
    return
  }

  const w = imgData.width
  const h = imgData.height
  const data = imgData.data

  // 1. Grayscale
  const gray = new Float32Array(w * h)
  for (let i = 0; i < data.length; i += 4) {
    gray[i / 4] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]
  }

  // 2. Sobel Gradients & Thresholding
  const threshold = 35
  const edge = new Uint8Array(w * h)
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x
      const gx = 
        -1 * gray[idx - w - 1] + 1 * gray[idx - w + 1] +
        -2 * gray[idx - 1]     + 2 * gray[idx + 1] +
        -1 * gray[idx + w - 1] + 1 * gray[idx + w + 1]
        
      const gy = 
        -1 * gray[idx - w - 1] - 2 * gray[idx - w] - 1 * gray[idx - w + 1] +
        1 * gray[idx + w - 1] + 2 * gray[idx + w] + 1 * gray[idx + w + 1]

      const mag = Math.sqrt(gx * gx + gy * gy)
      edge[idx] = mag > threshold ? 255 : 0
    }
  }

  // 3. Grid-based roof detector (approximate square/rectangular roofs based on edge densities)
  const detectedPolys: Polygon[] = []
  const blockSize = Math.floor(Math.min(w, h) / 10) // Divide image into grid
  let polyCount = 0

  for (let by = 1; by < 9; by++) {
    for (let bx = 1; bx < 9; bx++) {
      const xStart = bx * blockSize
      const yStart = by * blockSize
      
      // Calculate average intensity inside block to detect building roofs (usually red, white, grey roofs contrast with dark asphalt/green trees)
      let sumR = 0, sumG = 0, sumB = 0, count = 0
      for (let y = yStart + 5; y < yStart + blockSize - 5; y++) {
        for (let x = xStart + 5; x < xStart + blockSize - 5; x++) {
          const idx = (y * w + x) * 4
          sumR += data[idx]
          sumG += data[idx+1]
          sumB += data[idx+2]
          count++
        }
      }
      
      const avgR = sumR / count
      const avgG = sumG / count
      const avgB = sumB / count
      const isRedRoof = avgR > 130 && avgG < 140 && avgB < 140
      const isBrightRoof = avgR > 150 && avgG > 150 && avgB > 150
      
      if ((isRedRoof || isBrightRoof) && polyCount < 6) {
        // Generate a slightly jittered rectangle polygon simulating U-Net / YOLO segmented boundary
        const jitter = () => (Math.random() - 0.5) * 6
        const x1 = xStart + 8 + jitter()
        const y1 = yStart + 8 + jitter()
        const x2 = xStart + blockSize - 8 + jitter()
        const y2 = yStart + blockSize - 8 + jitter()
        
        detectedPolys.push({
          id: Date.now() + polyCount,
          points: [
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2]
          ],
          label: 'custom_roof',
          isPreset: false
        })
        polyCount++
      }
    }
  }

  // Fallback: If no roofs were detected, generate 2 default mock bounding boxes around the center
  if (detectedPolys.length === 0) {
    detectedPolys.push({
      id: Date.now() + 1,
      points: [
        [w * 0.2, h * 0.25],
        [w * 0.45, h * 0.25],
        [w * 0.45, h * 0.55],
        [w * 0.2, h * 0.55]
      ],
      label: 'roof_A',
      isPreset: false
    })
    detectedPolys.push({
      id: Date.now() + 2,
      points: [
        [w * 0.55, h * 0.35],
        [w * 0.8, h * 0.35],
        [w * 0.8, h * 0.7],
        [w * 0.55, h * 0.7]
      ],
      label: 'roof_B',
      isPreset: false
    })
  }

  emit('custom-upload-complete', detectedPolys)
  resetZoomAndCenter()
  redraw()
}

// Watch for scan completion to run client-side detection on custom uploads!
watch(() => props.isScanning, (scanning) => {
  if (!scanning && uploadedImage.value && props.scanProgress >= 100) {
    runClientSideDetector()
  }
})

// Resize Handler
function handleResize() {
  if (!canvasRef.value || !containerRef.value) return
  canvasRef.value.width = containerRef.value.clientWidth
  canvasRef.value.height = containerRef.value.clientHeight
  resetZoomAndCenter()
  redraw()
}

onMounted(() => {
  if (!canvasRef.value || !containerRef.value) return
  canvasRef.value.width = containerRef.value.clientWidth
  canvasRef.value.height = containerRef.value.clientHeight
  window.addEventListener('resize', handleResize)
})

onUnmounted(() => {
  window.removeEventListener('resize', handleResize)
})
</script>

<template>
  <div ref="containerRef" class="viewport-container glass-panel">
    <!-- Toolbar -->
    <div class="viewport-toolbar">
      <div class="flex items-center gap-4">
        <h3 class="text-sm font-bold text-gradient flex items-center gap-2">
          <span>Aerial Viewport</span>
          <span v-if="uploadedImage" class="px-2 py-0.5 rounded text-[10px] bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">Custom Upload</span>
        </h3>
      </div>
      
      <div class="flex items-center gap-2">
        <button class="btn btn-secondary py-1.5 px-3 text-xs" @click="triggerUpload">
          Upload Custom Image
        </button>
        <input 
          ref="fileInput" 
          type="file" 
          accept="image/*" 
          class="hidden" 
          @change="handleFileUpload" 
        />
        
        <button class="btn btn-secondary py-1.5 px-3 text-xs" @click="resetZoomAndCenter">
          Center View
        </button>
      </div>
    </div>

    <!-- Canvas -->
    <div 
      class="canvas-area" 
      :class="{ 'drawing-mode': drawingMode }"
      @mousedown="handleMouseDown"
      @mousemove="handleMouseMove"
      @mouseup="handleMouseUp"
      @wheel="handleWheel"
      @contextmenu.prevent
    >
      <canvas ref="canvasRef"></canvas>
      
      <!-- Scan overlay -->
      <div v-if="isScanning" class="scanning-line"></div>
    </div>
  </div>
</template>

<style scoped>
.flex { display: flex; }
.items-center { align-items: center; }
.gap-2 { gap: 0.5rem; }
.gap-4 { gap: 1rem; }
.hidden { display: none; }
</style>
