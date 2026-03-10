import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


SHAPE_NORMALIZATION = {
    "cross": "Cross",
    "square": "Square",
    "l-shape": "L-Shaped",
    "l-shaped": "L-Shaped",
    "l shape": "L-Shaped",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def normalize_shape_name(shape_name: str) -> str:
    if shape_name is None:
        raise ValueError("Shape label is missing.")
    normalized = SHAPE_NORMALIZATION.get(shape_name.strip().lower())
    if normalized is None:
        raise ValueError(f"Unsupported shape label: {shape_name}")
    return normalized


def list_images_recursive(root: Path) -> List[Path]:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in extensions)


def relative_posix_path(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def encode_shape(shape_name: str, label_map: Dict[str, int]) -> int:
    return label_map[normalize_shape_name(shape_name)]


def decode_shape(shape_id: int, label_map: Dict[str, int]) -> str:
    inverse_map = {value: key for key, value in label_map.items()}
    return inverse_map[shape_id]


def scale_keypoint(
    keypoint: Sequence[float],
    source_size: Tuple[int, int],
    target_size: Tuple[int, int],
) -> Tuple[float, float]:
    src_width, src_height = source_size
    dst_width, dst_height = target_size
    x, y = keypoint
    return (x * dst_width / src_width, y * dst_height / src_height)


def normalize_keypoint(
    keypoint: Sequence[float],
    image_size: Tuple[int, int],
) -> Tuple[float, float]:
    width, height = image_size
    x, y = keypoint
    return (x / width, y / height)


def denormalize_keypoint(
    keypoint: Sequence[float],
    image_size: Tuple[int, int],
) -> Tuple[float, float]:
    width, height = image_size
    x, y = keypoint
    return (x * width, y * height)


def clip_keypoint(
    keypoint: Sequence[float],
    image_size: Tuple[int, int],
) -> Tuple[float, float]:
    width, height = image_size
    x = float(np.clip(keypoint[0], 0.0, width - 1))
    y = float(np.clip(keypoint[1], 0.0, height - 1))
    return x, y


def generate_gaussian_heatmap(
    center: Sequence[float],
    heatmap_size: Tuple[int, int],
    sigma: float,
) -> np.ndarray:
    width, height = heatmap_size
    x = np.arange(width, dtype=np.float32)
    y = np.arange(height, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(x, y)
    center_x, center_y = center
    heatmap = np.exp(-((grid_x - center_x) ** 2 + (grid_y - center_y) ** 2) / (2 * sigma**2))
    return heatmap.astype(np.float32)


def heatmap_to_keypoints(heatmaps: torch.Tensor) -> torch.Tensor:
    batch_size, _, height, width = heatmaps.shape
    flat_indices = torch.argmax(heatmaps.view(batch_size, -1), dim=1)
    y = torch.div(flat_indices, width, rounding_mode="floor").float()
    x = (flat_indices % width).float()
    return torch.stack([x, y], dim=1)


def heatmap_to_normalized_keypoints(heatmaps: torch.Tensor) -> torch.Tensor:
    keypoints = heatmap_to_keypoints(heatmaps)
    _, _, height, width = heatmaps.shape
    keypoints[:, 0] = keypoints[:, 0] / max(width - 1, 1)
    keypoints[:, 1] = keypoints[:, 1] / max(height - 1, 1)
    return keypoints.clamp(0.0, 1.0)


def normalized_to_pixel_keypoints(
    normalized_keypoints: torch.Tensor,
    image_sizes: torch.Tensor,
) -> torch.Tensor:
    pixels = normalized_keypoints.clone()
    pixels[:, 0] = pixels[:, 0] * image_sizes[:, 0]
    pixels[:, 1] = pixels[:, 1] * image_sizes[:, 1]
    return pixels


def draw_keypoint(
    image: np.ndarray,
    keypoint: Sequence[float],
    label: str = "",
    color: Tuple[int, int, int] = (255, 0, 0),
) -> np.ndarray:
    canvas = image.copy()
    x, y = int(round(keypoint[0])), int(round(keypoint[1]))
    cv2.circle(canvas, (x, y), 10, color, thickness=-1)
    if label:
        cv2.putText(
            canvas,
            label,
            (x + 12, y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def draw_prediction_overlay(
    image: np.ndarray,
    predicted_keypoint: Sequence[float],
    ground_truth_keypoint: Sequence[float],
    predicted_label: str,
    ground_truth_label: str,
) -> np.ndarray:
    canvas = draw_keypoint(image, ground_truth_keypoint, label=f"GT: {ground_truth_label}", color=(0, 255, 0))
    canvas = draw_keypoint(canvas, predicted_keypoint, label=f"Pred: {predicted_label}", color=(255, 0, 0))
    return canvas


def tensor_to_image(image_tensor: torch.Tensor) -> np.ndarray:
    image = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    image = (image * IMAGENET_STD + IMAGENET_MEAN).clip(0.0, 1.0)
    return (image * 255).astype(np.uint8)


def softmax_probabilities(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=1)


def build_prediction_entry(x: float, y: float, shape_name: str) -> Dict:
    return {
        "mark": {"x": float(x), "y": float(y)},
        "verified_shape": normalize_shape_name(shape_name),
    }


def ensure_supported_backbone(backbone_name: str, supported: Iterable[str]) -> None:
    if backbone_name not in supported:
        supported_names = ", ".join(sorted(supported))
        raise ValueError(f"Unsupported backbone '{backbone_name}'. Choose from: {supported_names}")
