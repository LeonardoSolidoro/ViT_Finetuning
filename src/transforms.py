"""
Image augmentation pipelines.
"""

import torch
import timm
from torchvision import transforms


# ImageNet stats (default fallback)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_model_stats(model_name: str = None):
    """Retrieve mean and std for a specific timm model."""
    if model_name:
        try:
            cfg = timm.get_pretrained_cfg(model_name)
            if cfg and hasattr(cfg, "mean") and hasattr(cfg, "std"):
                return list(cfg.mean), list(cfg.std)
        except Exception:
            pass
    return IMAGENET_MEAN, IMAGENET_STD

def get_train_transform(image_size: int, aug_cfg: dict, model_name: str = None):
    """Augmented pipeline for training."""
    mean, std = get_model_stats(model_name)

    tfs = []

    # Resize + crop
    if aug_cfg["resize_pad"] is not None:
        tfs.append(
            transforms.Resize(
                (image_size + aug_cfg["resize_pad"], image_size + aug_cfg["resize_pad"])
            )
        )
        tfs.append(transforms.RandomCrop(image_size))
    else:
        tfs.append(transforms.Resize((image_size, image_size)))

    # Flips
    if aug_cfg["horizontal_flip"] is not None:
        tfs.append(transforms.RandomHorizontalFlip(p=aug_cfg["horizontal_flip"]))

    if aug_cfg["vertical_flip"] is not None:
        tfs.append(transforms.RandomVerticalFlip(p=aug_cfg["vertical_flip"]))

    # Rotation
    if aug_cfg["rotation_deg"] is not None:
        tfs.append(transforms.RandomRotation(degrees=aug_cfg["rotation_deg"]))

    # Color jitter
    if aug_cfg["color_jitter"] is not None:
        cj = aug_cfg["color_jitter"]
        tfs.append(
            transforms.ColorJitter(
                brightness=cj["brightness"],
                contrast=cj["contrast"],
                saturation=cj["saturation"],
                hue=cj["hue"],
            )
        )

    # Gaussian blur
    if aug_cfg["gaussian_blur"] is not None:
        blur = aug_cfg["gaussian_blur"]
        tfs.append(
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=blur["kernel_size"])],
                p=blur["p"],
            )
        )

    # Trivial augment wide
    if aug_cfg["trivial_augment_wide"] is not None:
        tfs.append(transforms.TrivialAugmentWide())

    # To tensor
    tfs.append(transforms.ToTensor())

    if aug_cfg["normalize"]:
        tfs.append(transforms.Normalize(mean=mean, std=std))

    return transforms.Compose(tfs)

def get_val_transform(image_size: int, model_name: str = None):
    """Deterministic pipeline for validation / inference."""
    mean, std = get_model_stats(model_name)

    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])