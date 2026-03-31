# Fine-Tuning Vision Transformers (ViT) for Custom Image Classification

A complete, production-ready PyTorch pipeline for fine-tuning Vision Transformer (ViT) architectures on custom image datasets. This project leverages `timm` (PyTorch Image Models) for state-of-the-art pretrained backbones, featuring configurable training loops, advanced augmentations, and TensorBoard logging.

## Features

- **Modular Architecture**: Clean separation between data loading (`src/dataset.py`), transformations (`src/transforms.py`), model definitions (`src/model.py`) and the training loop (`train.py`).
- **Configuration-Driven**: All hyperparameters, paths and model selections are governed by a centralized YAML configuration (`configs/config.yaml`).
- **Transfer Learning**: Built-in support for freezing the backbone and training the classification head on the custom dataset.
- **Robust Training Setup**: Utilizes AdamW optimizer, configurable training loop and customizable data augmentations.
- **Experiment Tracking**: Integrated with TensorBoard to monitor training/validation losses, accuracies and to track the configuration.

## Requirements

Install the dependencies via `pip`:
```bash
pip install -r requirements.txt
```

## Expected Data Structure

The dataset loader is structured to consume a CSV file mapping image filenames to their respective labels, alongside a directory containing the raw image files.

### 1. The CSV File
The first column should represent the filename and the second column should represent the label. The headers are ignored/renamed internally.
```csv
filename,label
image_0001.jpg,cat
image_0002.jpg,dog
image_0003.jpg,cat
```

### 2. The Project Directory
Ensure your paths in `configs/config.yaml` align with this structure:
```text
data/
├── train.csv
└── images/
    ├── image_0001.jpg
    ├── image_0002.jpg
    └── image_0003.jpg
```

## Usage

### Training

1. **Configure Parameters**: Adjust the settings in `configs/config.yaml`. Example updates include changing the `backbone` (e.g., `vit_base_patch16_224`), `batch_size`, `num_epochs`, `dropout`, `learning_rate`, `label_smoothing`, `weight_decay` and `augmentations`.
1. **Train the Model**: Run the training script.
   ```bash
   python train.py
   ```
2. **Monitor Progress**: Launch TensorBoard to watch the metrics.
   ```bash
   tensorboard --logdir runs
   ```

### Inference / Test Set Prediction

To generate predictions for a test folder of images, use `predict.py`. It requires passing the directory of test images and the desired output CSV path:
```bash
python predict.py --test_dir data/test_images --output outputs/predictions.csv
```
This script will automatically load the best trained model checkpoint, process the images exactly as configured and generate a CSV containing the filenames and predicted class labels.

## Repository Structure

```text
.
├── configs/
│   └── config.yaml          # Hyperparameters and paths
├── data/                    # Dataset (CSV and images)
├── src/
│   ├── dataset.py           # Custom Dataset and DataFrame builders
│   ├── model.py             # Model initialization (timm)
│   ├── transforms.py        # ImageNet-normalized augmentations
│   └── utils.py             # Seeding and checkpoint saving
├── train.ipynb              # Notebook version of the pipeline
├── train.py                 # Main training script
├── predict.py               # Test set prediction script
└── requirements.txt         # Dependencies
```
