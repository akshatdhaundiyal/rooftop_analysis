<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{
  activeModel: 'unet' | 'yolo'
  activeLayer: string | null
}>()

const emit = defineEmits<{
  (e: 'update:activeLayer', layer: string | null): void
}>()

interface LayerNode {
  id: string
  label: string
  fullName: string
  desc: string
  activationName: string
}

// U-Net Nodes
const unetNodes: LayerNode[] = [
  { 
    id: 'input', 
    label: 'INPUT', 
    fullName: 'Input Aerial Image', 
    desc: 'Original 3-channel (RGB) aerial or satellite imagery passed to the neural network.',
    activationName: 'Original pixels'
  },
  { 
    id: 'conv1', 
    label: 'ENCODER', 
    fullName: 'Contracting Convolutional Layers', 
    desc: 'Series of 3x3 double convolutions extracting spatial features like rooftop edges, textures, and material differences.',
    activationName: 'Feature Map: Sobel Edge Filtering'
  },
  { 
    id: 'pool', 
    label: 'POOL', 
    fullName: 'Max Pooling & Bottleneck', 
    desc: 'Reduces spatial resolution while increasing receptive fields. Gathers dense structural information about building boundaries.',
    activationName: 'Feature Map: Max-Pool Aggregation'
  },
  { 
    id: 'decoder', 
    label: 'DECODER', 
    fullName: 'Expanding Decoder & Skip Connections', 
    desc: 'Upsamples features using transposed convolutions. Combines high-resolution features from encoder via Skip Connections to refine pixel-perfect borders.',
    activationName: 'Feature Map: High-Contrast Boundaries'
  },
  { 
    id: 'output', 
    label: 'OUTPUT', 
    fullName: 'Semantic Sigmoid Classifier', 
    desc: 'A final 1x1 convolution mapping to a binary mask, indicating the probability of each pixel belonging to a rooftop.',
    activationName: 'Model Prediction: Probability Mask'
  }
]

// YOLOv8 Nodes
const yoloNodes: LayerNode[] = [
  { 
    id: 'input', 
    label: 'INPUT', 
    fullName: 'Input Aerial Image', 
    desc: 'High-res image downscaled to YOLO network dimensions (e.g. 640x640) for fast object inference.',
    activationName: 'Original pixels'
  },
  { 
    id: 'backbone', 
    label: 'BACKBONE', 
    fullName: 'CSPDarknet53 Backbone', 
    desc: 'Extracts deep multi-scale visual features from the image using cross-stage partial connections for extreme speed.',
    activationName: 'Backbone: Low-level Edge Features'
  },
  { 
    id: 'neck', 
    label: 'NECK', 
    fullName: 'PANet Feature Fusion', 
    desc: 'Fuses low-level spatial features with high-level semantic features using path aggregation networks to detect buildings of diverse scales.',
    activationName: 'Neck: Multi-Scale Texture Maps'
  },
  { 
    id: 'head', 
    label: 'HEAD', 
    fullName: 'Decoupled Detection Heads', 
    desc: 'Separate convolutional heads predicting bounding box offsets (regression) and class probabilities (classification) for each roof.',
    activationName: 'Head: Regression Prediction Map'
  }
]

const currentNodes = computed(() => {
  return props.activeModel === 'unet' ? unetNodes : yoloNodes
})

const selectedLayerInfo = computed(() => {
  return currentNodes.value.find(node => node.id === props.activeLayer) || null
})

function toggleLayer(layerId: string) {
  if (layerId === 'input') {
    emit('update:activeLayer', null)
  } else if (props.activeLayer === layerId) {
    emit('update:activeLayer', null)
  } else {
    emit('update:activeLayer', layerId)
  }
}
</script>

<template>
  <div class="glass-panel p-5">
    <h3 class="text-sm font-bold text-gradient mb-4 flex items-center gap-2">
      <span>Neural Network Visualizer</span>
    </h3>

    <p class="text-xs text-text-secondary mb-4">
      Click a network layer below to see how the model extracts features and processes boundaries.
    </p>

    <!-- Network Graph -->
    <div class="network-graph">
      <div 
        v-for="node in currentNodes" 
        :key="node.id"
        :data-label="node.label"
        class="net-node"
        :class="{ active: activeLayer === node.id || (node.id === 'input' && !activeLayer) }"
        @click="toggleLayer(node.id)"
      >
        <span class="text-[9px] font-bold">{{ node.id === 'input' ? 'IN' : node.id.slice(0, 4).toUpperCase() }}</span>
      </div>
    </div>

    <!-- Active Layer Description -->
    <div class="layer-details-box mt-8 p-4 rounded-xl bg-slate-900/40 border border-border-color">
      <div v-if="selectedLayerInfo">
        <h4 class="text-xs font-bold text-cyan-400 mb-1">{{ selectedLayerInfo.fullName }}</h4>
        <p class="text-xs text-text-secondary leading-relaxed mb-3">{{ selectedLayerInfo.desc }}</p>
        
        <div class="activation-preview-box">
          <div class="activation-details">
            <span class="block text-[10px] text-cyan-400 font-bold uppercase tracking-wider">Active Filter Overlay</span>
            <span class="text-xs text-text-primary font-medium">{{ selectedLayerInfo.activationName }}</span>
          </div>
        </div>
      </div>
      
      <div v-else>
        <h4 class="text-xs font-bold text-cyan-400 mb-1">Standard Inference Mode</h4>
        <p class="text-xs text-text-secondary leading-relaxed">
          The dashboard is displaying the final visual overlay output of the deep learning model.
        </p>
      </div>
    </div>
  </div>
</template>

<style scoped>
.p-5 { padding: 1.25rem; }
.p-4 { padding: 1rem; }
.mb-4 { margin-bottom: 1rem; }
.mb-1 { margin-bottom: 0.25rem; }
.mb-3 { margin-bottom: 0.75rem; }
.mt-8 { margin-top: 1.5rem; }
.flex { display: flex; }
.items-center { align-items: center; }
.gap-2 { gap: 0.5rem; }
.rounded-xl { border-radius: 12px; }
.bg-slate-900\/40 { background-color: rgba(15, 23, 42, 0.4); }
.border-border-color { border-color: rgba(255, 255, 255, 0.08); }
.text-xs { font-size: 0.75rem; }
.text-cyan-400 { color: var(--accent-cyan); }
.text-text-secondary { color: var(--text-secondary); }
.text-text-primary { color: var(--text-primary); }
.leading-relaxed { line-height: 1.625; }
.block { display: block; }
</style>
