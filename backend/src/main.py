import argparse
import sys
import train_unet
import train_yolo
import inference

def main():
    parser = argparse.ArgumentParser(
        description="🛰️ Rooftop Boundary Detection & Analytics Workspace CLI 🛰️",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Select workspace execution task')

    # Subparser for training U-Net
    parser_train_unet = subparsers.add_parser('train-unet', help='Train PyTorch U-Net Model')
    parser_train_unet.add_argument('--image_dir', type=str, default=None, help='Path to image training dataset directory')
    parser_train_unet.add_argument('--mask_dir', type=str, default=None, help='Path to ground-truth masks directory')
    parser_train_unet.add_argument('--epochs', type=int, default=3, help='Number of epochs to train (default: 3)')
    parser_train_unet.add_argument('--batch_size', type=int, default=2, help='Batch size (default: 2)')
    parser_train_unet.add_argument('--lr', type=float, default=1e-3, help='Learning rate (default: 1e-3)')

    # Subparser for training YOLOv8
    parser_train_yolo = subparsers.add_parser('train-yolo', help='Train Ultralytics YOLOv8 Segmentation Model')
    parser_train_yolo.add_argument('--dataset_yaml', type=str, default=None, help='Path to dataset.yaml config file')
    parser_train_yolo.add_argument('--epochs', type=int, default=2, help='Number of training epochs (default: 2)')
    parser_train_yolo.add_argument('--batch_size', type=int, default=2, help='Batch size (default: 2)')
    parser_train_yolo.add_argument('--imgsz', type=int, default=256, help='Resolution width/height (default: 256)')

    # Subparser for inference
    parser_inference = subparsers.add_parser('predict', help='Predict Rooftop Boundaries on Aerial Image')
    parser_inference.add_argument('--model_type', type=str, required=True, choices=['unet', 'yolo'], help='unet or yolo inference model')
    parser_inference.add_argument('--model_path', type=str, required=True, help='Path to saved weight checkpoint (.pth or .pt)')
    parser_inference.add_argument('--image_path', type=str, required=True, help='Path to test aerial image')
    parser_inference.add_argument('--output_dir', type=str, default='output', help='Folder path to save visual outputs')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command == 'train-unet':
        train_unet.main(
            image_dir=args.image_dir,
            mask_dir=args.mask_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr
        )
        
    elif args.command == 'train-yolo':
        train_yolo.main(
            dataset_yaml=args.dataset_yaml,
            epochs=args.epochs,
            batch_size=args.batch_size,
            imgsz=args.imgsz
        )
        
    elif args.command == 'predict':
        if args.model_type == 'unet':
            inference.run_unet_inference(
                model_path=args.model_path,
                image_path=args.image_path,
                output_dir=args.output_dir
            )
        else:
            inference.run_yolo_inference(
                model_path=args.model_path,
                image_path=args.image_path,
                output_dir=args.output_dir
            )

if __name__ == "__main__":
    main()
