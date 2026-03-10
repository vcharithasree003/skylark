# GCP Pose Estimation

Heatmap-based multitask pipeline for aerial Ground Control Point detection. The model predicts a dense keypoint heatmap for marker localization and a 3-class label for marker shape classification.

## What Changed

The project now targets the main localization failure modes directly:

- normalized keypoint coordinates are used as the canonical geometry representation
- keypoint supervision is a Gaussian heatmap instead of direct `(x, y)` regression
- the default backbone is `EfficientNet-B0` with ImageNet pretraining
- validation reports pose metrics in original-pixel space, including `PCK@10px`, `PCK@25px`, and `PCK@50px`
- TensorBoard logging and prediction visualization are included for debugging

## Project Structure

```text
gcp_pose_estimation/
├── README.md
├── requirements.txt
├── notebooks/
│   └── eda.ipynb
├── outputs/
│   ├── best_model.pth
│   └── predictions.json
├── scripts/
│   └── prepare_dataset.py
└── src/
    ├── config.py
    ├── dataset.py
    ├── inference.py
    ├── metrics.py
    ├── model.py
    ├── train.py
    ├── utils.py
    └── visualize_predictions.py
```

## Dataset

- Training images: `data/train_dataset/`
- Test images: `data/test_dataset/`
- Labels: `data/train_dataset/gcp_marks.json`

The loader reads nested folders, normalizes shape labels, applies Albumentations with keypoint support, rescales images to `512x512`, and generates a Gaussian heatmap target at `128x128`.

## Model

- Backbone: `EfficientNet-B0` by default, optional `ResNet34`
- Heatmap head: convolutional upsampling decoder that predicts a single-channel probability map
- Classification head: pooled feature classifier with 3 logits
- Keypoint extraction: `argmax` on the predicted heatmap

## Training Objective

```text
total_loss =
    MSE(pred_heatmap, gt_heatmap)
  + CrossEntropy(pred_shape_logits, gt_shape_class)
```

Ground-truth keypoints are normalized:

```text
x_norm = x / width
y_norm = y / height
```

Predictions are converted back to pixel space during evaluation and inference.

## Augmentations

- `HorizontalFlip`
- `VerticalFlip`
- `RandomRotate90`
- `RandomBrightnessContrast`
- `GaussianBlur`

## Metrics

- classification accuracy
- average keypoint distance in original pixels
- `PCK@10px`
- `PCK@25px`
- `PCK@50px`

## Install

```bash
cd gcp_pose_estimation
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```bash
python src/train.py --epochs 40 --batch-size 8 --backbone efficientnet_b0
```

Useful flags:

- `--backbone resnet34`
- `--device cpu`
- `--no-pretrained`
- `--resume`
- `--run-name experiment_01`

TensorBoard logs are written to `outputs/tensorboard/`.

## Monitor Training

```bash
tensorboard --logdir outputs/tensorboard
```

## Run Inference

```bash
python src/inference.py --checkpoint-path outputs/best_model.pth --output-path outputs/predictions.json
```

This generates a JSON file in the same structure as the training labels.

## Visualize Validation Predictions

```bash
python src/visualize_predictions.py --checkpoint-path outputs/best_model.pth --max-images 24
```

Output images are saved to `outputs/visualizations/` with predicted and ground-truth keypoints overlaid.

## Notes

- The previous direct coordinate regression approach was replaced because it underperformed on small markers in large aerial images.
- If pretrained weights cannot be downloaded in your environment, use `--no-pretrained`. Accuracy will usually be worse than with ImageNet initialization.
