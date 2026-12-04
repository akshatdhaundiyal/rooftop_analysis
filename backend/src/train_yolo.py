import os
from models.yolov8_detector import YOLORooftopDetector
from synthetic import write_synthetic_dataset
from yolo_labels import build_yolo_dataset

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTHETIC_TRAIN_SCENES = 16
SYNTHETIC_VAL_SCENES = 4


def generate_synthetic_yolo_dataset(imgsz=256, seed=0):
    """
    Generates synthetic scenes and converts their masks to YOLO polygon labels under
    backend/data/yolo_synthetic/. Returns the path to the dataset.yaml.
    """
    print("\n--- Generating Demo YOLOv8 Segmentation Dataset ---")
    base_dir = os.path.join(BACKEND_DIR, 'data', 'yolo_synthetic')
    splits = {}
    for split, count, seed_offset in [('train', SYNTHETIC_TRAIN_SCENES, 0), ('val', SYNTHETIC_VAL_SCENES, 1000)]:
        image_dir = os.path.join(base_dir, 'raw', split, 'images')
        mask_dir = os.path.join(base_dir, 'raw', split, 'masks')
        write_synthetic_dataset(image_dir, mask_dir, count, size=imgsz, seed=seed + seed_offset)
        splits[split] = (image_dir, mask_dir)

    yaml_path = build_yolo_dataset(splits, os.path.join(base_dir, 'dataset'))
    print(f"Generated synthetic YOLOv8 polygon dataset in '{base_dir}/dataset'")
    return yaml_path


def build_dataset_from_tiles(tile_dir):
    """Convert the train/ and val/ patches written by the tile command into a YOLO dataset."""
    splits = {
        split: (os.path.join(tile_dir, split, 'images'), os.path.join(tile_dir, split, 'masks'))
        for split in ('train', 'val')
    }
    return build_yolo_dataset(splits, os.path.join(BACKEND_DIR, 'data', 'yolo_dataset'))


def main(dataset_yaml=None, from_masks=None, epochs=2, batch_size=2, imgsz=256, device=None, seed=0):
    if dataset_yaml:
        print(f"\nStarting YOLOv8 custom training using dataset configuration: {dataset_yaml}")
    elif from_masks:
        dataset_yaml = build_dataset_from_tiles(from_masks)
        print(f"\nStarting YOLOv8 training on polygon labels built from masks in {from_masks}")
    else:
        dataset_yaml = generate_synthetic_yolo_dataset(imgsz=imgsz, seed=seed)
        print("\nStarting a demo YOLOv8 training execution...")

    # Initialize YOLOv8 segmentation detector
    detector = YOLORooftopDetector(model_path='yolov8n-seg.pt')

    print(f"Training parameters: epochs={epochs}, batch={batch_size}, imgsz={imgsz}")
    train_args = dict(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        workers=0, # Avoid multi-processing overhead in windows demo
        project=os.path.join(BACKEND_DIR, 'runs', 'segment'),
        seed=seed,
    )
    if device:
        train_args['device'] = device
    detector.model.train(**train_args)
    print("\nYOLOv8 Custom Training completed successfully!")

if __name__ == "__main__":
    main()
