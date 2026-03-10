import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import list_images_recursive, load_json, normalize_shape_name, relative_posix_path


def prepare_dataset(train_root: Path, labels_path: Path, test_root: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = load_json(labels_path)

    rows = []
    missing_shape = 0
    missing_image = 0
    for relative_path, annotation in labels.items():
        image_path = train_root / Path(relative_path)
        shape_name = annotation.get("verified_shape")
        if shape_name is None:
            missing_shape += 1
        if not image_path.exists():
            missing_image += 1

        rows.append(
            {
                "relative_path": relative_path,
                "image_path": str(image_path),
                "x": annotation.get("mark", {}).get("x"),
                "y": annotation.get("mark", {}).get("y"),
                "verified_shape": normalize_shape_name(shape_name) if shape_name else None,
                "exists": image_path.exists(),
            }
        )

    test_images = list_images_recursive(test_root)
    test_df = pd.DataFrame(
        {
            "relative_path": [relative_posix_path(path, test_root) for path in test_images],
            "image_path": [str(path) for path in test_images],
        }
    )
    train_df = pd.DataFrame(rows)

    train_csv = output_dir / "train_manifest.csv"
    test_csv = output_dir / "test_manifest.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    print(f"Saved train manifest to {train_csv}")
    print(f"Saved test manifest to {test_csv}")
    print(f"Training samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"Missing shape labels: {missing_shape}")
    print(f"Missing image paths: {missing_image}")


def parse_args():
    parser = argparse.ArgumentParser(description="Build CSV manifests for the GCP dataset.")
    parser.add_argument("--train-root", default=str(PROJECT_ROOT.parent / "data" / "train_dataset"))
    parser.add_argument("--labels-path", default=str(PROJECT_ROOT.parent / "data" / "train_dataset" / "gcp_marks.json"))
    parser.add_argument("--test-root", default=str(PROJECT_ROOT.parent / "data" / "test_dataset"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "prepared"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_dataset(
        train_root=Path(args.train_root),
        labels_path=Path(args.labels_path),
        test_root=Path(args.test_root),
        output_dir=Path(args.output_dir),
    )
