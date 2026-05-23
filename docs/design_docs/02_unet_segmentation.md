# 🧠 Milestone 02: U-Net Semantic Segmentation

This milestone covers the technical architecture, mathematical optimization functions, and training mechanics of the **U-Net Semantic Segmentation** pipeline.

---

## 🗺️ 1. Core Network Architecture

The U-Net architecture (`backend/src/models/unet.py`) is designed as a symmetric fully convolutional network (FCN) consisting of a contracting encoder path to extract deep context and an expanding decoder path to recover fine boundary detail.

```mermaid
graph TD
    In[Input Scene H x W x 3] --> Enc1[Encoder Block 1: 64 ch]
    Enc1 -->|Max Pool 2x2| Enc2[Encoder Block 2: 128 ch]
    Enc2 -->|Max Pool 2x2| Enc3[Encoder Block 3: 256 ch]
    Enc3 -->|Max Pool 2x2| Enc4[Encoder Block 4: 512 ch]
    Enc4 -->|Max Pool 2x2| Bottleneck[Bottleneck: 1024 ch]
    
    Bottleneck -->|Upconv 2x2| Dec4[Decoder Block 4: 512 ch]
    Enc4 -.->|Skip Connection| Dec4
    
    Dec4 -->|Upconv 2x2| Dec3[Decoder Block 3: 256 ch]
    Enc3 -.->|Skip Connection| Dec3
    
    Dec3 -->|Upconv 2x2| Dec2[Decoder Block 2: 128 ch]
    Enc2 -.->|Skip Connection| Dec2
    
    Dec2 -->|Upconv 2x2| Dec1[Decoder Block 1: 64 ch]
    Enc1 -.->|Skip Connection| Dec1
    
    Dec1 --> Out[1x1 Conv + Sigmoid: H x W x 1]
```

### Layer Transformations & Skip Connections
At each downsampling block $l$:
1.  **Double Convolution**:
    $$X_l = \text{ReLU}\Big(\text{BatchNorm}\big(\text{Conv2d}(X_{l-1})\big)\Big)$$
2.  **Max Pooling**: Halves spatial footprint:
    $$P_l(i,j) = \max_{0 \le m,n < 2} X_l(2i+m, 2j+n)$$
3.  **Transposed Convolution & Skip Concatenation**: The decoder expands channels and maps high-resolution layers:
    $$D_l = \text{Concat}\Big(\text{UpConv}(D_{l+1}),\ X_{\text{skip}}\Big)$$
    This matches semantic context with fine spatial boundaries.

---

## 🧮 2. Optimization Objective: Hybrid BCE-Dice Loss

To combat severe class imbalance in aerial photos (where background pixels dominate over building rooftops), we implement a hybrid optimization function.

$$\mathcal{L}_{\text{hybrid}} = 0.5 \cdot \mathcal{L}_{\text{BCE}} + 0.5 \cdot \mathcal{L}_{\text{Dice}}$$

1.  **Binary Cross Entropy (BCE)**:
    $$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$
2.  **Dice Loss (Overlap Tracking)**:
    $$\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum_{i=1}^N p_i g_i + \epsilon}{\sum_{i=1}^N p_i + \sum_{i=1}^N g_i + \epsilon}$$
    *(where $p_i$ is the predicted probability, $g_i$ is the ground-truth binary label, and $\epsilon = 10^{-5}$ prevents division by zero).*

---

## 🛰️ 3. On-The-Fly Synthetic Data Generation

To allow instant testing and verification without manual dataset downloads, `backend/src/train_unet.py` implements a synthetic satellite field generator.
*   **Geometric Shapes**: Randomly positions rectangular and polygonal building blocks on a 3-channel background canvas.
*   **Mask Tracing**: Concurrently draws white filled shapes on a single-channel black mask canvas, guaranteeing perfect spatial alignment.
*   **Sensor Noise Simulation**: Adds gaussian noise, random color shifts, and edge blur to the image canvas to mimic atmospheric scattering and sensor variations.
