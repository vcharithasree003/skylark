from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT.parent / "data"
TRAIN_ROOT = DATA_ROOT / "train_dataset"
TEST_ROOT = DATA_ROOT / "test_dataset"
LABELS_PATH = TRAIN_ROOT / "gcp_marks.json"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TENSORBOARD_DIR = OUTPUTS_DIR / "tensorboard"
VISUALIZATION_DIR = OUTPUTS_DIR / "visualizations"
DEBUG_SAMPLES_DIR = OUTPUTS_DIR / "debug_dataset"
VALIDATION_VIS_DIR = OUTPUTS_DIR / "validation_visualizations"
TEST_VIS_DIR = OUTPUTS_DIR / "test_visualizations"
DECISION_LOG_PATH = OUTPUTS_DIR / "decision_logs.json"


@dataclass(frozen=True)
class DataConfig:
    image_size: Tuple[int, int] = (512, 512)
    heatmap_size: Tuple[int, int] = (128, 128)
    gaussian_sigma: float = 2.5
    expected_original_size: Tuple[int, int] = (2048, 1365)
    batch_size: int = 8
    num_workers: int = 0
    val_fraction: float = 0.2
    random_seed: int = 42
    label_map: Dict[str, int] = field(
        default_factory=lambda: {"Cross": 0, "Square": 1, "L-Shaped": 2}
    )


@dataclass(frozen=True)
class TrainConfig:
    backbone: str = "efficientnet_b0"
    pretrained: bool = True
    epochs: int = 40
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    keypoint_loss_weight: float = 1.0
    classification_loss_weight: float = 1.0
    device: str = "cuda"
    checkpoint_name: str = "best_model.pth"


@dataclass(frozen=True)
class InferenceConfig:
    checkpoint_path: Path = OUTPUTS_DIR / "best_model.pth"
    predictions_path: Path = OUTPUTS_DIR / "predictions.json"


data_config = DataConfig()
train_config = TrainConfig()
inference_config = InferenceConfig()
