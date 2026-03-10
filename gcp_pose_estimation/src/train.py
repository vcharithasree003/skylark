import argparse
import json
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import DEBUG_SAMPLES_DIR, LABELS_PATH, OUTPUTS_DIR, TENSORBOARD_DIR, TRAIN_ROOT, data_config, train_config
from dataset import create_split_datasets, save_debug_samples
from metrics import classification_accuracy, compute_pck, mean_keypoint_distance
from model import MultiTaskGCPModel
from utils import heatmap_to_normalized_keypoints, normalized_to_pixel_keypoints, save_json, set_seed


def get_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_dataloaders(batch_size: int, num_workers: int):
    datasets = create_split_datasets(TRAIN_ROOT, LABELS_PATH, data_config)
    return {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
        )
        for split, dataset in datasets.items()
    }


def compute_losses(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    heatmap_loss_fn: nn.Module,
    ce_loss_fn: nn.Module,
) -> Dict[str, torch.Tensor]:
    heatmap_loss = heatmap_loss_fn(outputs["heatmaps"], batch["heatmap"])
    classification_loss = ce_loss_fn(outputs["logits"], batch["shape_label"])
    total_loss = (
        train_config.keypoint_loss_weight * heatmap_loss
        + train_config.classification_loss_weight * classification_loss
    )
    return {
        "total": total_loss,
        "heatmap": heatmap_loss,
        "classification": classification_loss,
    }


def run_epoch(model, loader, optimizer, device, train_mode: bool, debug_samples_to_print: int = 0):
    heatmap_loss_fn = nn.MSELoss()
    ce_loss_fn = nn.CrossEntropyLoss()

    if train_mode:
        model.train()
    else:
        model.eval()

    metrics = {
        "loss": 0.0,
        "heatmap_loss": 0.0,
        "classification_loss": 0.0,
        "accuracy": 0.0,
        "distance": 0.0,
        "pck@10px": 0.0,
        "pck@25px": 0.0,
        "pck@50px": 0.0,
    }
    total_samples = 0

    for batch in tqdm(loader, desc="train" if train_mode else "val", leave=False):
        images = batch["image"].to(device)
        heatmaps = batch["heatmap"].to(device)
        shape_labels = batch["shape_label"].to(device)
        normalized_keypoints = batch["normalized_keypoint"].to(device)
        original_sizes = batch["original_size"].to(device)
        ground_truth_pixels = batch["keypoint"].to(device)

        with torch.set_grad_enabled(train_mode):
            outputs = model(images)
            batch_for_loss = {"heatmap": heatmaps, "shape_label": shape_labels}
            losses = compute_losses(outputs, batch_for_loss, heatmap_loss_fn, ce_loss_fn)

            if train_mode:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                optimizer.step()

        batch_size = images.size(0)
        total_samples += batch_size
        predicted_keypoints = heatmap_to_normalized_keypoints(outputs["heatmaps"].detach())
        predicted_pixels = normalized_to_pixel_keypoints(predicted_keypoints, original_sizes.detach())
        pck_scores = compute_pck(predicted_keypoints, ground_truth_pixels.detach(), original_sizes.detach())

        metrics["loss"] += losses["total"].item() * batch_size
        metrics["heatmap_loss"] += losses["heatmap"].item() * batch_size
        metrics["classification_loss"] += losses["classification"].item() * batch_size
        metrics["accuracy"] += classification_accuracy(outputs["logits"].detach(), shape_labels.detach()) * batch_size
        metrics["distance"] += (
            mean_keypoint_distance(predicted_keypoints, ground_truth_pixels.detach(), original_sizes.detach())
            * batch_size
        )
        for key, value in pck_scores.items():
            metrics[key] += value * batch_size

        if not train_mode and debug_samples_to_print > 0:
            limit = min(debug_samples_to_print, batch_size)
            for sample_index in range(limit):
                gt_x, gt_y = ground_truth_pixels[sample_index].tolist()
                pred_x, pred_y = predicted_pixels[sample_index].tolist()
                width, height = original_sizes[sample_index].tolist()
                print(
                    f"GT: ({gt_x:.1f}, {gt_y:.1f}) | Pred: ({pred_x:.1f}, {pred_y:.1f}) | "
                    f"Image: {int(width)}x{int(height)}"
                )
                if pred_x < 0 or pred_x >= width or pred_y < 0 or pred_y >= height:
                    print("Warning: predicted keypoint exceeded image dimensions.")
            debug_samples_to_print = 0

    return {key: value / total_samples for key, value in metrics.items()}


def load_history(history_path: Path):
    if history_path.exists():
        with history_path.open("r", encoding="utf-8") as file:
            return json.load(file)
    return []


def train(args):
    set_seed(data_config.random_seed)
    device = get_device(args.device)
    loaders = build_dataloaders(args.batch_size, args.num_workers)
    save_debug_samples(loaders["val"].dataset, DEBUG_SAMPLES_DIR, num_samples=10)
    model = MultiTaskGCPModel(backbone_name=args.backbone, pretrained=not args.no_pretrained).to(device)
    optimizer = Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_val_loss = float("inf")
    history_path = Path(args.output_dir) / "training_history.json"
    history = load_history(history_path) if args.resume else []
    start_epoch = 1
    checkpoint_path = Path(args.output_dir) / args.checkpoint_name
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(Path(args.tensorboard_dir) / args.run_name))

    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        best_val_loss = checkpoint.get("val_loss", best_val_loss)
        start_epoch = checkpoint.get("epoch", 0) + 1
        optimizer_state = checkpoint.get("optimizer_state_dict")
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
        print(f"Resumed from {checkpoint_path} at epoch {start_epoch - 1}")

    end_epoch = start_epoch + args.epochs - 1
    for epoch in range(start_epoch, end_epoch + 1):
        train_metrics = run_epoch(model, loaders["train"], optimizer, device, train_mode=True)
        val_metrics = run_epoch(
            model,
            loaders["val"],
            optimizer,
            device,
            train_mode=False,
            debug_samples_to_print=args.debug_prints,
        )

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        print(
            f"Epoch {epoch:02d}/{end_epoch} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_dist={val_metrics['distance']:.2f} | "
            f"val_pck25={val_metrics['pck@25px']:.4f}"
        )

        for split, split_metrics in (("train", train_metrics), ("val", val_metrics)):
            for metric_name, metric_value in split_metrics.items():
                writer.add_scalar(f"{split}/{metric_name}", metric_value, epoch)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "backbone": args.backbone,
                    "image_size": data_config.image_size,
                    "heatmap_size": data_config.heatmap_size,
                    "label_map": data_config.label_map,
                    "val_loss": best_val_loss,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
            print(f"Saved checkpoint to {checkpoint_path}")

        save_json(history, history_path)

    writer.close()
    print(f"Training history saved to {history_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train the multitask GCP pose estimation model.")
    parser.add_argument("--backbone", default=train_config.backbone, choices=["efficientnet_b0", "resnet34"])
    parser.add_argument("--epochs", type=int, default=train_config.epochs)
    parser.add_argument("--batch-size", type=int, default=data_config.batch_size)
    parser.add_argument("--num-workers", type=int, default=data_config.num_workers)
    parser.add_argument("--learning-rate", type=float, default=train_config.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=train_config.weight_decay)
    parser.add_argument("--device", default=train_config.device)
    parser.add_argument("--output-dir", default=str(OUTPUTS_DIR))
    parser.add_argument("--tensorboard-dir", default=str(TENSORBOARD_DIR))
    parser.add_argument("--run-name", default="heatmap_run")
    parser.add_argument("--checkpoint-name", default=train_config.checkpoint_name)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--debug-prints", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
