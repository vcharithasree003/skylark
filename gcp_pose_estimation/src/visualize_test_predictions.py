import argparse
import random
from pathlib import Path

import cv2
import torch

from config import DECISION_LOG_PATH, OUTPUTS_DIR, TEST_ROOT, TEST_VIS_DIR, data_config
from dataset import GCPDataset
from model import MultiTaskGCPModel
from utils import (
    build_prediction_entry,
    decode_shape,
    draw_keypoint,
    heatmap_to_normalized_keypoints,
    normalized_to_pixel_keypoints,
    save_json,
    softmax_probabilities,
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


def visualize_test_predictions(args):
    random.seed(args.seed)
    device = get_device(args.device)
    model, checkpoint = load_checkpoint(Path(args.checkpoint_path), device)
    label_map = checkpoint.get("label_map", data_config.label_map)
    dataset = GCPDataset(
        image_root=Path(args.test_root),
        data_config=data_config,
        labels_path=None,
        is_train=False,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    indices = random.sample(range(len(dataset)), k=min(args.num_images, len(dataset)))
    decision_logs = []

    for output_index, dataset_index in enumerate(indices, start=1):
        sample = dataset[dataset_index]
        image = sample["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(image)
            probabilities = softmax_probabilities(outputs["logits"]).cpu()[0]
            normalized_keypoint = heatmap_to_normalized_keypoints(outputs["heatmaps"]).cpu()

        predicted_label_index = int(torch.argmax(probabilities).item())
        predicted_label = decode_shape(predicted_label_index, label_map)
        confidence = float(probabilities[predicted_label_index].item())

        resized_size = torch.tensor([data_config.image_size], dtype=torch.float32)
        predicted_resized = normalized_to_pixel_keypoints(normalized_keypoint, resized_size)[0].tolist()
        original_size = sample["original_size"].unsqueeze(0)
        predicted_original = normalized_to_pixel_keypoints(normalized_keypoint, original_size)[0].tolist()

        vis_image = tensor_to_image(sample["image"])
        vis_image = draw_keypoint(vis_image, predicted_resized, label=f"{predicted_label} ({confidence:.2f})")
        output_path = output_dir / f"vis_{output_index}.jpg"
        cv2.imwrite(str(output_path), cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))

        shape_probabilities = {
            decode_shape(class_index, label_map): float(probabilities[class_index].item())
            for class_index in range(len(label_map))
        }
        decision_logs.append(
            {
                "image_path": sample["relative_path"],
                "predicted_keypoint": build_prediction_entry(
                    predicted_original[0], predicted_original[1], predicted_label
                )["mark"],
                "predicted_shape": predicted_label,
                "shape_probabilities": shape_probabilities,
                "confidence_score": confidence,
            }
        )

    save_json(decision_logs, Path(args.decision_log_path))
    print(f"Saved {len(decision_logs)} test visualizations to {output_dir}")
    print(f"Saved decision logs to {args.decision_log_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize 20 test predictions and save decision logs.")
    parser.add_argument("--checkpoint-path", default=str(OUTPUTS_DIR / "best_model.pth"))
    parser.add_argument("--test-root", default=str(TEST_ROOT))
    parser.add_argument("--output-dir", default=str(TEST_VIS_DIR))
    parser.add_argument("--decision-log-path", default=str(DECISION_LOG_PATH))
    parser.add_argument("--num-images", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


if __name__ == "__main__":
    visualize_test_predictions(parse_args())
