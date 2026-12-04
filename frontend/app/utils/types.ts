export type Point = [number, number]

export interface ImageSize {
  width: number
  height: number
}

export interface ImageInfo extends ImageSize {
  name: string
}

export interface Defect {
  category: string
  severity?: string
  note?: string
}

// A rooftop outline in image pixel coordinates (x right, y down). The ring is open: the last point does not repeat the first.
export interface Polygon {
  id: number
  points: Point[]
  label?: string
  confidence?: number
  defects?: Defect[]
}
