import argparse
import os
import yaml
import pandas as pd
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

from src.transforms import get_val_transform
from src.model import get_model
from src.dataset import InferenceDataset

def main():
    parser = argparse.ArgumentParser(description="Predict using the trained ViT model")
    parser.add_argument("--test_dir", required=True, type=str, help="Directory containing test images")
    parser.add_argument("--output", required=True, type=str, help="Path to save predictions (e.g. predictions.csv)")
    parser.add_argument("--config", default="configs/config.yaml", type=str, help="Path to config file")
    
    args = parser.parse_args()

    # 1. Load configuration
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    exp_cfg = cfg["experiment"]
    CLASSES = cfg["model"]["classes"]
    BACKBONE = cfg["model"]["backbone"]
    IMG_SIZE = cfg["model"]["image_size"]
    
    checkpoints_dir = cfg["paths"].get("checkpoints_dir", "models")
    ckpt_path = os.path.join(checkpoints_dir, exp_cfg["name"], f"best_{BACKBONE}.pth")

    NUM_WORKERS = os.cpu_count() or 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Prepare the model
    print(f"Loading model architecture: {BACKBONE}")
    model = get_model(BACKBONE, num_classes=len(CLASSES), pretrained=False, dropout=0.0)
    
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}. Please train the model first or check config paths.")
    
    print(f"Loading weights from {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device)
    model.eval()

    # 3. Prepare data
    print(f"Preparing data from {args.test_dir}")
    transform = get_val_transform(IMG_SIZE, model_name=BACKBONE)
    dataset = InferenceDataset(args.test_dir, transform=transform)
    
    # Use a reasonable batch size for inference
    batch_size = cfg["training"].get("batch_size", 32)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # 4. Predict
    print("Running inference...")
    results = []
    
    with torch.no_grad():
        for images, filenames in loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            
            for filename, pred_idx in zip(filenames, preds):
                results.append({
                    "filename": filename,
                    "prediction": CLASSES[pred_idx]
                })

    # 5. Save results
    df = pd.DataFrame(results)
    df.to_csv(args.output, index=False)
    print(f"Successfully saved {len(df)} predictions to {args.output}")

if __name__ == "__main__":
    main()
