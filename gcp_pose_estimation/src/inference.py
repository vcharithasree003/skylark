import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import TEST_ROOT, data_config, inference_config
from dataset import GCPDataset
from model import MultiTaskGCPModel
from utils import (
    build_prediction_entry,
    decode_shape,
    heatmap_to_normalized_keypoints,
    normalized_to_pixel_keypoints,
    save_json,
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


def run_inference(args):
    device = get_device(args.device)
    model, checkpoint = load_checkpoint(Path(args.checkpoint_path), device)
    label_map = checkpoint.get("label_map", data_config.label_map)

    dataset = GCPDataset(
        image_root=Path(args.test_root),
        data_config=data_config,
        labels_path=None,
        is_train=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    predictions = {}
    for batch in tqdm(loader, desc="inference"):
        images = batch["image"].to(device)
        outputs = model(images)
        normalized_keypoints = heatmap_to_normalized_keypoints(outputs["heatmaps"]).cpu()
        predicted_labels = outputs["logits"].argmax(dim=1).detach().cpu().numpy()
        original_sizes = batch["original_size"]
        pixel_keypoints = normalized_to_pixel_keypoints(normalized_keypoints, original_sizes).numpy()
        relative_paths = batch["relative_path"]

        for relative_path, keypoint, label_id, original_size in zip(
            relative_paths, pixel_keypoints, predicted_labels, original_sizes.numpy()
        ):
            x = float(max(0.0, min(keypoint[0], original_size[0] - 1)))
            y = float(max(0.0, min(keypoint[1], original_size[1] - 1)))
            predictions[relative_path] = build_prediction_entry(
                x,
                y,
                decode_shape(int(label_id), label_map),
            )

    save_json(predictions, Path(args.output_path))
    print(f"Predictions saved to {args.output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference on the test dataset.")
    parser.add_argument("--checkpoint-path", default=str(inference_config.checkpoint_path))
    parser.add_argument("--test-root", default=str(TEST_ROOT))
    parser.add_argument("--output-path", default=str(inference_config.predictions_path))
    parser.add_argument("--batch-size", type=int, default=data_config.batch_size)
    parser.add_argument("--num-workers", type=int, default=data_config.num_workers)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


if __name__ == "__main__":
    run_inference(parse_args())
