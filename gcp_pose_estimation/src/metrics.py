from typing import Dict, Iterable

import torch

from utils import normalized_to_pixel_keypoints


def classification_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = torch.argmax(logits, dim=1)
    return (predictions == targets).float().mean().item()


def keypoint_distances_in_pixels(
    predicted_keypoints: torch.Tensor,
    ground_truth_pixels: torch.Tensor,
    image_sizes: torch.Tensor,
) -> torch.Tensor:
    predicted_pixels = normalized_to_pixel_keypoints(predicted_keypoints, image_sizes)
    return torch.norm(predicted_pixels - ground_truth_pixels, dim=1)


def mean_keypoint_distance(
    predicted_keypoints: torch.Tensor,
    ground_truth_pixels: torch.Tensor,
    image_sizes: torch.Tensor,
) -> float:
    return keypoint_distances_in_pixels(predicted_keypoints, ground_truth_pixels, image_sizes).mean().item()


def compute_pck(
    predicted_keypoints: torch.Tensor,
    ground_truth_pixels: torch.Tensor,
    image_sizes: torch.Tensor,
    thresholds: Iterable[int] = (10, 25, 50),
) -> Dict[str, float]:
    distances = keypoint_distances_in_pixels(predicted_keypoints, ground_truth_pixels, image_sizes)
    return {
        f"pck@{threshold}px": (distances < threshold).float().mean().item()
        for threshold in thresholds
    }
