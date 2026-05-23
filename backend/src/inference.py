import os
import argparse
import cv2
import numpy as np
import torch
import json

from models.unet import UNet
from models.yolov8_detector import YOLORooftopDetector
from models.dataset import get_val_transforms

def run_unet_inference(model_path, image_path, output_dir, threshold=0.5, img_size=256):
    """
    Runs a trained PyTorch U-Net model on the target image, draws overlay, and extracts contours.
    """
    print(f"Running U-Net inference on: {image_path}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load U-Net Model
    model = UNet(n_channels=3, n_classes=1)
    # Handle CPU mapping if trained on GPU
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # 2. Load and Preprocess Image
    original_img = cv2.imread(image_path)
    h, w, c = original_img.shape
    
    # Apply standard validation transformations
    transform = get_val_transforms(img_size)
    augmented = transform(image=cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))
    img_tensor = augmented['image'].unsqueeze(0).to(device) # Add batch dimension

    # 3. Predict Mask
    with torch.no_grad():
        output = model(img_tensor)
        predict = torch.sigmoid(output).squeeze().cpu().numpy() # Remove batch dimensions
        
    # Resize mask back to original resolution
    predict_resized = cv2.resize(predict, (w, h))
    
    # Binary Thresholding
    binary_mask = (predict_resized > threshold).astype(np.uint8) * 255
    
    # 4. Extract Contours (Polygons) using OpenCV
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 5. Create Visual Overlay
    overlay_img = original_img.copy()
    cv2.drawContours(overlay_img, contours, -1, (200, 180, 20), 2) # Draw cyan boundaries
    
    # Highlight inside boundaries with semi-translucency
    mask_colored = np.zeros_like(original_img)
    cv2.drawContours(mask_colored, contours, -1, (180, 150, 0), -1)
    overlay_img = cv2.addWeighted(overlay_img, 0.7, mask_colored, 0.3, 0)
    
    # 6. Save Results
    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(os.path.join(output_dir, 'output_mask.png'), binary_mask)
    cv2.imwrite(os.path.join(output_dir, 'output_overlay.png'), overlay_img)
    
    # Generate GeoJSON
    geojson_path = os.path.join(output_dir, 'output_boundaries.geojson')
    save_geojson(contours, w, h, geojson_path)
    
    print(f"U-Net Inference finished successfully! Output saved in: {output_dir}")
    print(f"Detected {len(contours)} buildings in the aerial view.")

def run_yolo_inference(model_path, image_path, output_dir, conf=0.25):
    """
    Runs YOLOv8 segmentation on the target image, draws bounding boxes, overlays and extracts polygons.
    """
    print(f"Running YOLOv8 inference on: {image_path}")
    
    # 1. Load YOLOv8 Detector
    detector = YOLORooftopDetector(model_path=model_path)
    
    # 2. Load Image
    original_img = cv2.imread(image_path)
    h, w, _ = original_img.shape
    
    # 3. Detect & Segment
    boxes, masks = detector.detect_and_segment(image_path, conf_threshold=conf)
    
    # 4. Create Visual Overlay
    overlay_img = original_img.copy()
    
    # Draw YOLO Bounding Boxes
    for box in boxes:
        x1, y1, x2, y2, confidence, class_id = box
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(overlay_img, (x1, y1), (x2, y2), (240, 60, 60), 2)
        cv2.putText(overlay_img, f"rooftop: {confidence:.2f}", (x1, y1 - 8), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 60, 60), 1)
        
    # Draw Instance Segmentation contours
    cv2.drawContours(overlay_img, masks, -1, (240, 60, 60), 2)
    
    # Save Results
    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(os.path.join(output_dir, 'output_overlay.png'), overlay_img)
    
    # Generate binary mask
    binary_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(binary_mask, masks, -1, 255, -1)
    cv2.imwrite(os.path.join(output_dir, 'output_mask.png'), binary_mask)
    
    # Generate GeoJSON
    geojson_path = os.path.join(output_dir, 'output_boundaries.geojson')
    save_geojson(masks, w, h, geojson_path)
    
    print(f"YOLOv8 Inference finished successfully! Output saved in: {output_dir}")
    print(f"Detected {len(masks)} buildings in the aerial view.")

def save_geojson(contours, img_w, img_h, save_path):
    """
    Saves extracted boundary coordinates into a valid GeoJSON FeatureCollection.
    """
    base_lat, base_lon = 39.7392, -104.9903
    deg_per_px = 0.000002
    
    features = []
    
    for idx, cnt in enumerate(contours):
        # Format OpenCV contours [[[[x, y]]], ...] to [[x, y], ...] list
        points = cnt.squeeze()
        if len(points.shape) < 2 or points.shape[0] < 3:
            continue
            
        geo_points = []
        for pt in points:
            x, y = pt[0], pt[1]
            lon = base_lon + x * deg_per_px
            lat = base_lat - y * deg_per_px
            geo_points.append([lon, lat])
            
        # GeoJSON Polygon must close
        geo_points.append(geo_points[0])
        
        feature = {
            "type": "Feature",
            "properties": {
                "id": idx + 1,
                "label": "rooftop",
                "confidence": 0.94
            },
            "geometry": {
                "type": "Polygon",
                "coordinates": [geo_points]
            }
        }
        features.append(feature)
        
    geojson = {
        "type": "FeatureCollection",
        "features": features
    }
    
    with open(save_path, 'w') as f:
        json.dump(geojson, f, indent=2)
        
    print(f"Exported GIS boundaries to: {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run U-Net or YOLOv8 inference on Rooftop Images")
    parser.add_argument('--model_type', type=str, default='unet', choices=['unet', 'yolo'], help='unet or yolo inference')
    parser.add_argument('--model_path', type=str, required=True, help='Path to checkpoint weight file (.pth or .pt)')
    parser.add_argument('--image_path', type=str, required=True, help='Path to aerial test image')
    parser.add_argument('--output_dir', type=str, default='output', help='Path to save output graphics')
    
    args = parser.parse_args()
    
    if args.model_type == 'unet':
        run_unet_inference(args.model_path, args.image_path, args.output_dir)
    else:
        run_yolo_inference(args.model_path, args.image_path, args.output_dir)
