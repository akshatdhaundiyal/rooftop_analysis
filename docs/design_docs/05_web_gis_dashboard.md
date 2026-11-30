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

## 👁️ 3. Client-Side Roof Detection (Edge Tracing)

"Run AI Boundary Detection" traces roofs from the pixels of the displayed image, for presets and uploads alike. An offscreen canvas draws the image at its natural size and reads the `ImageData.data` buffer, so the result does not depend on zoom or pan. Detection (`frontend/app/utils/detection.ts`) then runs:

$$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix} * I, \quad G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix} * I$$

1.  Convert to grayscale and apply the horizontal ($G_x$) and vertical ($G_y$) Sobel kernels above.
2.  Threshold the gradient magnitude $M = \sqrt{G_x^2 + G_y^2}$ to an edge mask.
3.  Close gaps of up to two pixels in broken edges (dilate, then erode).
4.  Label the 4-connected regions enclosed by edges; regions touching the image border are the surroundings and are ignored.
5.  Trace each region's outline and simplify it with the same Ramer-Douglas-Peucker rule the backend uses (tolerance 1% of the perimeter).
6.  Drop regions smaller than 0.1% or larger than 25% of the image.

The same pixels always give the same roofs. When nothing is found the dashboard shows zero roofs and a message. This is edge tracing, not a trained model: it is repeatable, not accurate, and the thresholds are constants at the top of `detection.ts`.

---

## 🐳 4. SSR-Safe Browser API Safeguards

Because Nuxt 4 performs Server-Side Rendering (SSR), components are compiled and setup methods are executed in a Node.js server environment prior to client-side hydration. 

*   **The Issue**: Browser-only APIs, such as `new Image()`, do not exist in Node.js and throw a `ReferenceError: Image is not defined` when compiled or loaded on the server.
*   **The Guard Pattern**: To ensure SSR safety, browser constructors are initialized conditionally checking the existence of the global `window` object:
    ```typescript
    const img = typeof window !== 'undefined' ? new Image() : null
    ```
*   **Safe Invocation**: Downstream calls (such as setting the image source, binding the onload handler, or running coordinate updates) check for the existence of `img` before proceeding, preventing server-side reference errors.

---

## 📥 5. Importing Backend GeoJSON

**Import GeoJSON from backend** loads a file written by `predict` or `label-defects` (schema in milestone 04). The dashboard replaces the current roofs with the file's roofs, drawn from each feature's `pixel_ring`, and:

*   sets the pixel scale from `gsd_m_per_px` when the file has one (the slider now covers 13.3 pixels per metre, AIRS resolution) and leaves it unchanged otherwise;
*   warns, but still loads, when the file's image size differs from the displayed image;
*   shows each roof's confidence and defect list in the selected-roof panel and counts roofs with defects in the statistics;
*   rejects a file that is not JSON or lacks `rooftop_meta` or `pixel_ring`, keeping the existing roofs, and skips and counts any roof whose outline has fewer than three points.

To see backend results on real imagery, open a PNG patch written by `tile` with **Upload Custom Image**, then import the GeoJSON `predict` produced for it. Browsers cannot decode GeoTIFF, which is why `tile` writes PNG.

---

## 📤 6. Exports and Editing

*   **GeoJSON** export writes the same schema (milestone 04), so a dashboard export can be imported again. The dashboard has no georeference of its own, so the geometry sits on a fixed anchor and `georeferenced` is false.
*   **YOLOv8 segmentation labels** write one polygon line per roof, normalised by the displayed image's real width and height.
*   **COCO** export uses the displayed image's real dimensions and the uploaded file's name.
*   Confidence appears in an export only for roofs that have one.
*   Right-clicking a hovered vertex of the selected roof deletes it, down to a minimum of three vertices.
*   The model tab is named **YOLOv8 Instance**: it draws each roof's outline and box, labelled with its confidence when it has one.
