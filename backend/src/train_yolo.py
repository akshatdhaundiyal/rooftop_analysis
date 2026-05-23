import os
import cv2
import numpy as np
from models.yolov8_detector import YOLORooftopDetector

def generate_synthetic_yolo_dataset():
    """
    Generates a mock training dataset in standard YOLOv8 format:
    - data/yolo_synthetic/images/ (contains aerial photos)
    - data/yolo_synthetic/labels/ (contains .txt file with 'class x_center y_center w h')
    """
    print("\n--- Generating Demo YOLOv8 Bbox Dataset ---")
    base_dir = 'data/yolo_synthetic'
    img_train_dir = os.path.join(base_dir, 'images')
    lbl_train_dir = os.path.join(base_dir, 'labels')
    
    os.makedirs(img_train_dir, exist_ok=True)
    os.makedirs(lbl_train_dir, exist_ok=True)
    
    img_w, img_h = 512, 512
    
    for i in range(5):
        # Create a satellite field image
        img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        img[:, :] = [30, 80, 40] # green background
        
        # Rooftops bounding boxes to write
        # Bbox formats: [class, x_center, y_center, width, height] (normalized)
        bboxes = []
        
        # Roof 1
        cv2.rectangle(img, (80, 80), (220, 200), (160, 160, 160), -1) # Gray roof
        x_c = ((80 + 220) / 2) / img_w
        y_c = ((80 + 200) / 2) / img_h
        w_n = (220 - 80) / img_w
        h_n = (200 - 80) / img_h
        bboxes.append(f"0 {x_c:.6f} {y_c:.6f} {w_n:.6f} {h_n:.6f}")
        
        # Roof 2
        cv2.rectangle(img, (280, 260), (440, 400), (170, 70, 70), -1) # Red roof
        x_c = ((280 + 440) / 2) / img_w
        y_c = ((260 + 400) / 2) / img_h
        w_n = (440 - 280) / img_w
        h_n = (400 - 260) / img_h
        bboxes.append(f"0 {x_c:.6f} {y_c:.6f} {w_n:.6f} {h_n:.6f}")
        
        # Save image
        cv2.imwrite(os.path.join(img_train_dir, f"scene_{i}.png"), img)
        
        # Save label text file
        with open(os.path.join(lbl_train_dir, f"scene_{i}.txt"), 'w') as f:
            f.write('\n'.join(bboxes))
            
    print(f"Generated 5 YOLOv8 annotation scenes in '{base_dir}/'")
    
    # Generate the yaml configuration
    yaml_path = os.path.join(base_dir, 'dataset.yaml')
    YOLORooftopDetector.generate_yolo_dataset_yaml(
        train_img_dir=img_train_dir,
        val_img_dir=img_train_dir, # reuse for val in demo
        class_names=['rooftop'],
        save_path=yaml_path
    )
    return yaml_path

def main(dataset_yaml=None, epochs=2, batch_size=2, imgsz=256):
    if not dataset_yaml:
        # No dataset provided, run quick synthetic demo
        dataset_yaml = generate_synthetic_yolo_dataset()
        print("\nStarting a demo YOLOv8 training execution...")
    else:
        print(f"\nStarting YOLOv8 custom training using dataset configuration: {dataset_yaml}")
        
    # Initialize YOLOv8 segmentation detector
    detector = YOLORooftopDetector(model_path='yolov8n-seg.pt')
    
    # Run ultralytics trainer
    # Using small parameters for instant verification
    print(f"Training parameters: epochs={epochs}, batch={batch_size}, imgsz={imgsz}")
    try:
        detector.model.train(
            data=dataset_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            workers=0, # Avoid multi-processing overhead in windows demo
            project='runs/detect'
        )
        print("\nYOLOv8 Custom Training completed successfully!")
    except Exception as e:
        print(f"\nError during YOLOv8 training: {e}")
        print("Note: YOLOv8 requires proper PyTorch GPU setup or PyTorch dependencies to run training loops on Windows.")

if __name__ == "__main__":
    main()
