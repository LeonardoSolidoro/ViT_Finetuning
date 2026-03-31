"""
Custom dataset and data loading utilities for image classification tasks.
"""
import os
import pandas as pd
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset

def build_dataframe(csv_path, image_dir, class_to_idx):
    df = pd.read_csv(csv_path)
    df.rename(columns={df.columns[0]: "filename", df.columns[1]: "label"}, inplace=True)
    image_dir = Path(image_dir)
    df["filepath"] = df["filename"].apply(lambda f: str(image_dir / f))
    df["file_exists"] = df["filepath"].apply(os.path.exists)
    df["label_idx"] = df["label"].map(class_to_idx)
    return df

def summarise(df):
    print("=" * 50)
    print(f"Total samples : {len(df)}")
    print(f"Missing files : {(~df['file_exists']).sum()}")
    print(f"Unknown labels: {df['label_idx'].isna().sum()}")
    print()
    print("Class distribution:")
    dist = df.groupby("label").size().reset_index(name="count")
    dist["pct"] = (dist["count"] / len(df) * 100).round(1)
    print(dist.to_string(index=False))
    print("=" * 50)


class CustomDataset(Dataset):
    def __init__(self, df, transform=None, return_path=False):
        self.df = df[df["file_exists"]].reset_index(drop=True)
        self.transform = transform
        self.return_path = return_path

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["filepath"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(row["label_idx"], dtype=torch.long)
        if self.return_path:
            return image, label, row["filepath"]
        return image, label
    

class InferenceDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = Path(image_dir)
        # Supported image formats
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        self.image_paths = [
            p for p in self.image_dir.iterdir() 
            if p.is_file() and p.suffix.lower() in valid_extensions
        ]
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, img_path.name