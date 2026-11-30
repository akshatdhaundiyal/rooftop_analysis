import argparse
import os
import sys
import train_unet
import train_yolo
import inference
import vectorize
import tiling
import defects

def main():
    parser = argparse.ArgumentParser(
        description="🛰️ Rooftop Boundary Detection & Analytics Workspace CLI 🛰️",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Select workspace execution task')

    parser_tile = subparsers.add_parser('tile', help='Cut large image/mask tiles into PNG training patches')
    parser_tile.add_argument('--image_dir', type=str, required=True, help='Folder of large image tiles (GeoTIFF or PNG)')
    parser_tile.add_argument('--mask_dir', type=str, required=True, help='Folder of matching mask tiles')
    parser_tile.add_argument('--output_dir', type=str, required=True, help='Folder to write train/ val/ and patches.json into')
    parser_tile.add_argument('--patch_size', type=int, default=512, help='Patch width/height in pixels (default: 512)')
    parser_tile.add_argument('--stride', type=int, default=None, help='Step between patches (default: patch_size)')
    parser_tile.add_argument('--val_fraction', type=float, default=0.2, help='Share of source tiles held out for validation (default: 0.2)')
    parser_tile.add_argument('--max_empty_fraction', type=float, default=0.1, help='Largest share of kept patches that may contain no roof (default: 0.1)')
    parser_tile.add_argument('--seed', type=int, default=0, help='Seed for the train/val split (default: 0)')

    # Subparser for training U-Net
    parser_train_unet = subparsers.add_parser('train-unet', help='Train PyTorch U-Net Model')
    parser_train_unet.add_argument('--image_dir', type=str, default=None, help='Path to image training dataset directory')
    parser_train_unet.add_argument('--mask_dir', type=str, default=None, help='Path to ground-truth masks directory')
    parser_train_unet.add_argument('--epochs', type=int, default=3, help='Number of epochs to train (default: 3)')
    parser_train_unet.add_argument('--batch_size', type=int, default=2, help='Batch size (default: 2)')
    parser_train_unet.add_argument('--lr', type=float, default=1e-3, help='Learning rate (default: 1e-3)')
    parser_train_unet.add_argument('--data_dir', type=str, default=None, help='Folder written by the tile command (holds train/ and val/)')
    parser_train_unet.add_argument('--img_size', type=int, default=256, help='Training resolution width/height (default: 256)')
    parser_train_unet.add_argument('--seed', type=int, default=0, help='Seed for data generation, splitting and weights (default: 0)')
    parser_train_unet.add_argument('--val_fraction', type=float, default=0.2, help='Share of --image_dir held out for validation (default: 0.2)')

    # Subparser for training YOLOv8
    parser_train_yolo = subparsers.add_parser('train-yolo', help='Train Ultralytics YOLOv8 Segmentation Model')
    parser_train_yolo.add_argument('--dataset_yaml', type=str, default=None, help='Path to dataset.yaml config file')
    parser_train_yolo.add_argument('--epochs', type=int, default=2, help='Number of training epochs (default: 2)')
    parser_train_yolo.add_argument('--batch_size', type=int, default=2, help='Batch size (default: 2)')
    parser_train_yolo.add_argument('--imgsz', type=int, default=256, help='Resolution width/height (default: 256)')
    parser_train_yolo.add_argument('--from_masks', type=str, default=None, help='Folder written by the tile command; polygon labels are generated from its masks')
    parser_train_yolo.add_argument('--device', type=str, default=None, help="Training device, e.g. 'cpu' or '0' (default: auto)")

    # Subparser for inference
    parser_inference = subparsers.add_parser('predict', help='Predict Rooftop Boundaries on Aerial Image')
    parser_inference.add_argument('--model_type', type=str, required=True, choices=['unet', 'yolo'], help='unet or yolo inference model')
    parser_inference.add_argument('--model_path', type=str, required=True, help='Path to saved weight checkpoint (.pth or .pt)')
    parser_inference.add_argument('--image_path', type=str, required=True, help='Path to test aerial image')
    parser_inference.add_argument('--output_dir', type=str, default='output', help='Folder path to save visual outputs')
    parser_inference.add_argument('--threshold', type=float, default=0.5, help='U-Net mask probability threshold (default: 0.5)')
    parser_inference.add_argument('--conf', type=float, default=0.25, help='YOLO minimum instance confidence (default: 0.25)')
    parser_inference.add_argument('--img_size', type=int, default=256, help='U-Net input resolution; match the training size (default: 256)')
    parser_inference.add_argument('--simplify', type=float, default=vectorize.DEFAULT_SIMPLIFY_FRACTION, help='Outline simplification tolerance as a fraction of perimeter; 0 keeps every traced vertex (default: 0.01)')
    parser_inference.add_argument('--min_area', type=float, default=vectorize.DEFAULT_MIN_AREA, help='Drop roofs smaller than this many square pixels (default: 50)')
    parser_inference.add_argument('--anchor_lat', type=float, default=vectorize.ANCHOR_LAT, help='Latitude of the image top-left when it has no georeference')
    parser_inference.add_argument('--anchor_lon', type=float, default=vectorize.ANCHOR_LON, help='Longitude of the image top-left when it has no georeference')
    parser_inference.add_argument('--deg_per_px', type=float, default=vectorize.DEG_PER_PX, help='Degrees per pixel when the image has no georeference')

    parser_defects = subparsers.add_parser('label-defects', help='Label roof defects with Gemini (sends roof crops to Google)')
    parser_defects.add_argument('--geojson', type=str, required=True, help='GeoJSON written by the predict command')
    parser_defects.add_argument('--image_path', type=str, required=True, help='The image that predict was run on')
    parser_defects.add_argument('--output', type=str, default=None, help='Where to write the labelled GeoJSON (default: <geojson>_defects.geojson). To resume an interrupted run without re-sending labelled roofs, pass this file as --geojson')
    parser_defects.add_argument('--max_roofs', type=int, default=defects.DEFAULT_MAX_ROOFS, help='Most roofs to send, largest first (default: 25)')
    parser_defects.add_argument('--model', type=str, default=None, help='Gemini model name (default: GEMINI_MODEL or ' + defects.DEFAULT_MODEL + ')')
    parser_defects.add_argument('--categories', type=str, default=None, help='Comma-separated defect categories to use instead of the defaults')
    parser_defects.add_argument('--force', action='store_true', help='Send every roof again, even ones that already have labels')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command == 'tile':
        try:
            tiling.tile_dataset(
                image_dir=args.image_dir,
                mask_dir=args.mask_dir,
                output_dir=args.output_dir,
                patch_size=args.patch_size,
                stride=args.stride,
                val_fraction=args.val_fraction,
                max_empty_fraction=args.max_empty_fraction,
                seed=args.seed
            )
        except ValueError as error:
            sys.exit(f"Error: {error}")

    elif args.command == 'label-defects':
        output = args.output or os.path.splitext(args.geojson)[0] + '_defects.geojson'
        categories = [c.strip() for c in args.categories.split(',') if c.strip()] if args.categories else None
        try:
            defects.label_defects(
                geojson_path=args.geojson,
                image_path=args.image_path,
                output_path=output,
                max_roofs=args.max_roofs,
                model=args.model,
                categories=categories,
                force=args.force
            )
        except ValueError as error:
            sys.exit(f"Error: {error}")

    elif args.command == 'train-unet':
        train_unet.main(
            image_dir=args.image_dir,
            mask_dir=args.mask_dir,
            data_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            img_size=args.img_size,
            seed=args.seed,
            val_fraction=args.val_fraction
        )
        
    elif args.command == 'train-yolo':
        train_yolo.main(
            dataset_yaml=args.dataset_yaml,
            from_masks=args.from_masks,
            epochs=args.epochs,
            batch_size=args.batch_size,
            imgsz=args.imgsz,
            device=args.device
        )
        
    elif args.command == 'predict':
        shared = dict(
            model_path=args.model_path,
            image_path=args.image_path,
            output_dir=args.output_dir,
            simplify_fraction=args.simplify,
            min_area=args.min_area,
            anchor_lat=args.anchor_lat,
            anchor_lon=args.anchor_lon,
            deg_per_px=args.deg_per_px
        )
        try:
            if args.model_type == 'unet':
                inference.run_unet_inference(threshold=args.threshold, img_size=args.img_size, **shared)
            else:
                inference.run_yolo_inference(conf=args.conf, **shared)
        except ValueError as error:
            sys.exit(f"Error: {error}")

if __name__ == "__main__":
    main()
