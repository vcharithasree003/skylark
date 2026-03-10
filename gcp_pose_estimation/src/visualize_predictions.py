import argparse
from pathlib import Path

import cv2
import torch
from torch.utils.data import DataLoader

from config import LABELS_PATH, TRAIN_ROOT, VALIDATION_VIS_DIR, OUTPUTS_DIR, data_config
from dataset import create_split_datasets
from model import MultiTaskGCPModel
from utils import (
    decode_shape,
    draw_prediction_overlay,
    heatmap_to_normalized_keypoints,
    normalized_to_pixel_keypoints,
    tensor_to_image,
)


def get_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_checkpoint(model_path: Path, device: torch.device):
    checkpoint = torch.load(model_path, map_location=device)
    model = MultiTaskGCPModel(
        backbone_name=checkpoint.get("backbone", "efficientnet_b0"),
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()
    return model, checkpoint


def visualize(args):
    device = get_device(args.device)
    model, checkpoint = load_checkpoint(Path(args.checkpoint_path), device)
    label_map = checkpoint.get("label_map", data_config.label_map)
    val_dataset = create_split_datasets(TRAIN_ROOT, LABELS_PATH, data_config)["val"]
    loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    for batch in loader:
        images = batch["image"].to(device)
        outputs = model(images)
        predicted_keypoints = heatmap_to_normalized_keypoints(outputs["heatmaps"]).cpu()
        predicted_labels = outputs["logits"].argmax(dim=1).cpu()
        ground_truth_keypoints = batch["normalized_keypoint"]

        image_sizes = torch.tensor(
            [data_config.image_size for _ in range(images.size(0))],
            dtype=torch.float32,
        )
        predicted_pixels = normalized_to_pixel_keypoints(predicted_keypoints, image_sizes).numpy()
        ground_truth_pixels = normalized_to_pixel_keypoints(ground_truth_keypoints, image_sizes).numpy()

        for index in range(images.size(0)):
            image = tensor_to_image(batch["image"][index])
            overlay = draw_prediction_overlay(
                image=image,
                predicted_keypoint=predicted_pixels[index],
                ground_truth_keypoint=ground_truth_pixels[index],
                predicted_label=decode_shape(int(predicted_labels[index]), label_map),
                ground_truth_label=decode_shape(int(batch["shape_label"][index]), label_map),
            )
            output_path = output_dir / f"val_prediction_{saved:03d}.jpg"
            cv2.imwrite(str(output_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            saved += 1
            if saved >= args.max_images:
                print(f"Saved {saved} visualizations to {output_dir}")
                return

    print(f"Saved {saved} visualizations to {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize validation predictions against ground truth.")
    parser.add_argument("--checkpoint-path", default=str(OUTPUTS_DIR / "best_model.pth"))
    parser.add_argument("--output-dir", default=str(VALIDATION_VIS_DIR))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=data_config.num_workers)
    parser.add_argument("--max-images", type=int, default=24)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


if __name__ == "__main__":
    visualize(parse_args())
