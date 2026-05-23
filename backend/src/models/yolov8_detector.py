import os
import cv2
import numpy as np
from ultralytics import YOLO

class YOLORooftopDetector:
    """
    Wrapper class for YOLOv8 rooftop detection and instance segmentation.
    Integrates the Ultralytics engine for object bounding boxes or semantic masks.
    """
    def __init__(self, model_path='yolov8n-seg.pt'):
        # Load a pretrained YOLOv8 segmentation model (or custom trained weights)
        self.model = YOLO(model_path)

    def detect_and_segment(self, image_path, conf_threshold=0.25):
        """
        Runs YOLOv8 instance segmentation model on the image.
        Returns:
            boxes: Array of bounding boxes [x1, y1, x2, y2, confidence]
            masks: List of polygon contours (numpy arrays of shape [N, 2] in pixel coords)
        """
        results = self.model(image_path, conf=conf_threshold)
        result = results[0]
        
        boxes = []
        masks = []
        
        if result.boxes is not None:
            boxes = result.boxes.data.cpu().numpy() # [x1, y1, x2, y2, confidence, class_id]
            
        if result.masks is not None:
            # Get normalized polygon segments
            polygon_segments = result.masks.xyn
            # Convert to absolute pixel coordinates
            img_h, img_w = result.orig_shape
            for seg in polygon_segments:
                if len(seg) > 0:
                    pixel_coords = seg * np.array([img_w, img_h])
                    masks.append(pixel_coords.astype(np.int32))
                    
        return boxes, masks

    @staticmethod
    def convert_polygon_to_yolo_bbox(points, img_w, img_h, class_id=0):
        """
        Converts a list of polygon vertices [[x1, y1], [x2, y2], ...] 
        into standard normalized YOLOv8 bounding box label line.
        """
        xs = [pt[0] for pt in points]
        ys = [pt[1] for pt in points]
        
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        
        # Calculate centers and sizes
        x_center = ((min_x + max_x) / 2) / img_w
        y_center = ((min_y + max_y) / 2) / img_h
        width = (max_x - min_x) / img_w
        height = (max_y - min_y) / img_h
        
        return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"

    @staticmethod
    def generate_yolo_dataset_yaml(train_img_dir, val_img_dir, class_names=['rooftop'], save_path='dataset.yaml'):
        """
        Generates the standard dataset.yaml config file required to train custom YOLOv8.
        """
        yaml_content = f"""
path: {os.path.abspath(os.path.dirname(train_img_dir))} # dataset root dir
train: {os.path.basename(train_img_dir)} # train images
val: {os.path.basename(val_img_dir)} # val images

# Classes
names:
"""
        for idx, name in enumerate(class_names):
            yaml_content += f"  {idx}: {name}\n"
            
        with open(save_path, 'w') as f:
            f.write(yaml_content.strip())
            
        print(f"Generated YOLO config YAML at: {save_path}")

if __name__ == "__main__":
    # Test loading model and utilities
    detector = YOLORooftopDetector()
    print("YOLOv8 Detector initialized successfully!")
