# 🖥️ Milestone 05: Web GIS Viewport & Real-Time Analytics

This milestone covers the technical architecture, mathematical viewport transformations, and real-time calculations powering the **Interactive Web GIS Dashboard** (`frontend/app`).

---

## 🎨 1. Viewport Coordinates Math & Snipping

The canvas (`SatelliteCanvas.vue`) applies dynamic coordinate translation and scale transformations to allow responsive panning and zooming.

### Viewport Transformation Matrix
Every render frame maps image space to screen pixels using translation vector $(t_x, t_y)$ and zoom scale factor $z$:

$$\begin{bmatrix} X_{\text{screen}} \\ Y_{\text{screen}} \end{bmatrix} = z \cdot \begin{bmatrix} X_{\text{image}} \\ Y_{\text{image}} \end{bmatrix} + \begin{bmatrix} t_x \\ t_y \end{bmatrix}$$

### Inverse Projection (Mouse Coordinates)
To draw or modify boundaries, mouse coordinates are remapped back to image-relative pixels using the inverse transform:

$$X_{\text{image}} = \frac{X_{\text{screen}} - t_x}{z}, \quad Y_{\text{image}} = \frac{Y_{\text{screen}} - t_y}{z}$$

### Interactive Vertex Highlight/Snapping Snips
Snapping calculates the Euclidean distance between the mouse coordinates and all existing polygon vertices:

$$d = \sqrt{(X_{\text{mouse}} - X_{\text{vertex}})^2 + (Y_{\text{mouse}} - Y_{\text{vertex}})^2}$$

If $d < 8$ pixels, the vertex snaps to the cursor, enabling smooth dragging, editing, or deletion.

---

## 🧮 2. Real-Time Spatial Area & Solar Analytics

### A. Gauss's Area (Shoelace Formula)
To compute polygon area in pixels, we apply the **Shoelace Formula**:

$$\text{Area}_{\text{pixels}} = \frac{1}{2} \left| \sum_{i=1}^{n-1} (x_i y_{i+1} - x_{i+1} y_i) + (x_n y_1 - x_1 y_n) \right|$$

Then, physical area in square meters ($m^2$) is scaled using the Ground Sample Distance (GSD) resolution factor $S$ (pixels/meter):

$$\text{Area}_{m^2} = \frac{\text{Area}_{\text{pixels}}}{S^2}$$

### B. Solar Panel Layout & Energy Yield Estimations
*   **Usable Surface**: Reduced by $0.8$ ($80\%$) to account for architectural setbacks, shading, and chimney vents.
*   **Max Solar Modules**: Usable area is divided by standard module physical size ($1.7 m^2$):
    $$\text{Max Modules} = \left\lfloor \frac{\text{Area}_{m^2} \cdot 0.8}{1.7} \right\rfloor$$
*   **Annual Yield Production ($kWh$)**: Determined by localized annual solar radiation $R$ ($kWh/m^2$), module efficiency $\eta$ ($20\%$), and standard performance ratio losses ($75\%$):
    $$\text{Yield} = (\text{Area}_{m^2} \cdot 0.8) \cdot R \cdot \eta \cdot 0.75$$

---

## 👁️ 3. Client-Side Edge Detection (Sobel Convolutions)

For custom satellite image uploads, an offscreen canvas extracts the raw pixels `ImageData.data` buffer and applies horizontal ($G_x$) and vertical ($G_y$) **Sobel kernels** to compute spatial gradients:

$$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix} * I, \quad G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix} * I$$

High-gradient magnitudes ($M = \sqrt{G_x^2 + G_y^2}$) are isolated and thresholded to instantly trace building edges locally in the browser, providing a zero-latency preview before launching neural models.

---

## 🐳 4. SSR-Safe Browser API Safeguards

Because Nuxt 4 performs Server-Side Rendering (SSR), components are compiled and setup methods are executed in a Node.js server environment prior to client-side hydration. 

*   **The Issue**: Browser-only APIs, such as `new Image()`, do not exist in Node.js and throw a `ReferenceError: Image is not defined` when compiled or loaded on the server.
*   **The Guard Pattern**: To ensure SSR safety, browser constructors are initialized conditionally checking the existence of the global `window` object:
    ```typescript
    const img = typeof window !== 'undefined' ? new Image() : null
    ```
*   **Safe Invocation**: Downstream calls (such as setting the image source, binding the onload handler, or running coordinate updates) check for the existence of `img` before proceeding, preventing server-side reference errors.
