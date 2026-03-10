from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config import DataConfig
from utils import (
    clip_keypoint,
    draw_keypoint,
    encode_shape,
    generate_gaussian_heatmap,
    list_images_recursive,
    load_json,
    normalize_keypoint,
    tensor_to_image,
    normalize_shape_name,
    relative_posix_path,
    scale_keypoint,
)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class SampleRecord:
    relative_path: str
    image_path: Path
    keypoint: Optional[Sequence[float]]
    shape_name: Optional[str]


def build_transforms(image_size, is_train: bool) -> A.Compose:
    transforms = []
    if is_train:
        transforms.extend(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            ]
        )

    transforms.extend(
        [
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )

    return A.Compose(
        transforms,
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    )


class GCPDataset(Dataset):
    def __init__(
        self,
        image_root: Path,
        data_config: DataConfig,
        labels_path: Optional[Path] = None,
        records: Optional[List[SampleRecord]] = None,
        is_train: bool = True,
        include_unlabeled: bool = False,
        strict_images: bool = True,
    ) -> None:
        self.image_root = Path(image_root)
        self.data_config = data_config
        self.labels_path = Path(labels_path) if labels_path else None
        self.is_train = is_train
        self.include_unlabeled = include_unlabeled
        self.strict_images = strict_images
        self.transform = build_transforms(data_config.image_size, is_train=is_train)
        self.records = records if records is not None else self._build_records()

    def _build_records(self) -> List[SampleRecord]:
        if self.labels_path is None:
            image_paths = list_images_recursive(self.image_root)
            return [
                SampleRecord(
                    relative_path=relative_posix_path(path, self.image_root),
                    image_path=path,
                    keypoint=None,
                    shape_name=None,
                )
                for path in image_paths
            ]

        labels = load_json(self.labels_path)
        records: List[SampleRecord] = []
        for relative_path, annotation in labels.items():
            image_path = self.image_root / Path(relative_path)
            if not image_path.exists():
                if self.strict_images:
                    raise FileNotFoundError(f"Missing image referenced in labels: {image_path}")
                continue

            shape_name = annotation.get("verified_shape")
            if shape_name is None and not self.include_unlabeled:
                continue

            normalized_shape = normalize_shape_name(shape_name) if shape_name else None
            mark = annotation.get("mark", {})
            keypoint = (float(mark["x"]), float(mark["y"])) if "x" in mark and "y" in mark else None
            records.append(
                SampleRecord(
                    relative_path=relative_path,
                    image_path=image_path,
                    keypoint=keypoint,
                    shape_name=normalized_shape,
                )
            )
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        record = self.records[index]
        image = cv2.imread(str(record.image_path))
        if image is None:
            raise ValueError(f"Failed to load image: {record.image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_height, original_width = image.shape[:2]
        resized_width, resized_height = self.data_config.image_size

        resized_image = cv2.resize(
            image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )

        if record.keypoint is not None:
            scaled_keypoint = (
                float(record.keypoint[0]) * (resized_width / original_width),
                float(record.keypoint[1]) * (resized_height / original_height),
            )
            transformed = self.transform(image=resized_image, keypoints=[scaled_keypoint])
            transformed_keypoint = clip_keypoint(transformed["keypoints"][0], self.data_config.image_size)
        else:
            transformed = self.transform(image=resized_image, keypoints=[(0.0, 0.0)])
            transformed_keypoint = (0.0, 0.0)

        normalized_keypoint = normalize_keypoint(transformed_keypoint, self.data_config.image_size)
        heatmap_keypoint = scale_keypoint(
            transformed_keypoint,
            source_size=self.data_config.image_size,
            target_size=self.data_config.heatmap_size,
        )
        heatmap = generate_gaussian_heatmap(
            center=heatmap_keypoint,
            heatmap_size=self.data_config.heatmap_size,
            sigma=self.data_config.gaussian_sigma,
        )

        sample = {
            "image": transformed["image"].float(),
            "relative_path": record.relative_path,
            "image_path": str(record.image_path),
            "original_size": torch.tensor([original_width, original_height], dtype=torch.float32),
            "normalized_keypoint": torch.tensor(normalized_keypoint, dtype=torch.float32),
            "resized_keypoint": torch.tensor(transformed_keypoint, dtype=torch.float32),
            "heatmap": torch.from_numpy(heatmap).unsqueeze(0),
            "has_label": torch.tensor(record.keypoint is not None and record.shape_name is not None),
        }

        if record.keypoint is not None:
            sample["keypoint"] = torch.tensor(record.keypoint, dtype=torch.float32)
        else:
            sample["keypoint"] = torch.tensor((0.0, 0.0), dtype=torch.float32)

        if record.shape_name is not None:
            sample["shape_label"] = torch.tensor(
                encode_shape(record.shape_name, self.data_config.label_map), dtype=torch.long
            )
        else:
            sample["shape_label"] = torch.tensor(-1, dtype=torch.long)

        return sample


def create_split_datasets(
    image_root: Path,
    labels_path: Path,
    data_config: DataConfig,
) -> Dict[str, GCPDataset]:
    full_dataset = GCPDataset(
        image_root=image_root,
        labels_path=labels_path,
        data_config=data_config,
        is_train=True,
    )

    total_size = len(full_dataset.records)
    indices = np.arange(total_size)
    rng = np.random.default_rng(data_config.random_seed)
    rng.shuffle(indices)
    split_index = int(total_size * (1 - data_config.val_fraction))
    train_indices = indices[:split_index]
    val_indices = indices[split_index:]

    train_records = [full_dataset.records[idx] for idx in train_indices]
    val_records = [full_dataset.records[idx] for idx in val_indices]

    return {
        "train": GCPDataset(
            image_root=image_root,
            labels_path=labels_path,
            data_config=data_config,
            records=train_records,
            is_train=True,
        ),
        "val": GCPDataset(
            image_root=image_root,
            labels_path=labels_path,
            data_config=data_config,
            records=val_records,
            is_train=False,
        ),
    }


def save_debug_samples(dataset: GCPDataset, output_dir: Path, num_samples: int = 10) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(min(num_samples, len(dataset))):
        sample = dataset[index]
        image = tensor_to_image(sample["image"])
        debug_image = draw_keypoint(image, sample["resized_keypoint"].tolist(), label="scaled_gt", color=(255, 0, 0))
        save_path = output_dir / f"debug_{index:02d}.jpg"
        cv2.imwrite(str(save_path), cv2.cvtColor(debug_image, cv2.COLOR_RGB2BGR))
