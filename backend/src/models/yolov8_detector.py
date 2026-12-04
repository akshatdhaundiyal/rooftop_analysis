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
            boxes: Array of bounding boxes [x1, y1, x2, y2, confidence, class_id]
            masks: List of polygon contours (numpy arrays of shape [N, 2] in pixel coords)
            scores: Instance confidence for each entry of masks, in the same order
        """
        results = self.model(image_path, conf=conf_threshold)
        result = results[0]

        boxes = []
        masks = []
        scores = []

        if result.boxes is not None:
            boxes = result.boxes.data.cpu().numpy()

        if result.masks is not None:
            img_h, img_w = result.orig_shape
            instance_scores = result.boxes.conf.cpu().numpy()
            for seg, score in zip(result.masks.xyn, instance_scores):
                if len(seg) > 0:
                    pixel_coords = seg * np.array([img_w, img_h])
                    masks.append(pixel_coords.astype(np.int32))
                    scores.append(float(score))

        return boxes, masks, scores

    @staticmethod
    def generate_yolo_dataset_yaml(dataset_root, class_names=['rooftop'], save_path='dataset.yaml'):
        """
        Generates the standard dataset.yaml config file required to train custom YOLOv8
        for a dataset laid out as images/{train,val} and labels/{train,val} under dataset_root.
        """
        yaml_content = f"""
path: {os.path.abspath(dataset_root)} # dataset root dir
train: images/train # train images
val: images/val # val images

# Classes
names:
"""
        for idx, name in enumerate(class_names):
            yaml_content += f"  {idx}: {name}" + chr(10)

        with open(save_path, 'w') as f:
            f.write(yaml_content.strip())

        print(f"Generated YOLO config YAML at: {save_path}")

if __name__ == "__main__":
    # Test loading model and utilities
    detector = YOLORooftopDetector()
    print("YOLOv8 Detector initialized successfully!")
