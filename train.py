import os
import yaml

import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from torch.utils.tensorboard import SummaryWriter

from src.utils import set_seed, save_model
from src.dataset import build_dataframe, summarise, CustomDataset
from src.transforms import get_train_transform, get_val_transform
from src.model import get_model, freeze_backbone

def main():
    # 1. Load configuration
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    exp_cfg = cfg["experiment"]

    SEED = cfg["training"]["seed"]
    VAL_SPLIT = cfg["training"]["val_split"]
    BATCH_SIZE = cfg["training"]["batch_size"]
    EPOCHS = cfg["training"]["num_epochs"]
    LR = cfg["training"]["learning_rate"]
    WD = cfg["training"]["weight_decay"]
    DROPOUT = cfg["model"]["dropout"]
    LABEL_SMOOTHING = cfg["training"]["label_smoothing"]

    BACKBONE = cfg["model"]["backbone"]
    PRETRAINED = cfg["model"]["pretrained"]
    IMG_SIZE = cfg["model"]["image_size"]
    CLASSES = cfg["model"]["classes"]

    set_seed(SEED)

    NUM_WORKERS = os.cpu_count() or 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 2. Prepare data
    csv_path = cfg["paths"]["train_csv"]
    image_dir = cfg["paths"]["image_dir"]

    classes_to_idx = {cls: idx for idx, cls in enumerate(CLASSES)}

    df = build_dataframe(csv_path, image_dir, classes_to_idx)
    summarise(df)

    df_valid = df[df["file_exists"] & df["label_idx"].notna()].copy()
    df_valid = df_valid.reset_index(drop=True)

    train_df, val_df = train_test_split(
        df_valid, test_size=VAL_SPLIT, stratify=df_valid["label_idx"], random_state=SEED
    )

    print(f"Train: {len(train_df)} | Val: {len(val_df)}")

    augmentation_train = cfg["augmentation"]["train"]
    train_ds = CustomDataset(
        train_df, 
        transform=get_train_transform(IMG_SIZE, aug_cfg=augmentation_train, model_name=BACKBONE)
    )
    val_ds = CustomDataset(
        val_df, 
        transform=get_val_transform(IMG_SIZE, model_name=BACKBONE)
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # 3. Build model
    model = get_model(BACKBONE, num_classes=len(CLASSES), pretrained=PRETRAINED, dropout=DROPOUT)
    model = model.to(device)

    # 4. Setup loss, optimizer, scheduler, writer
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    writer = SummaryWriter(log_dir=f"runs/{exp_cfg['name']}", config=cfg)

    best_val_acc = 0.0
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    # 5. Training Loop
    for epoch in range(1, EPOCHS + 1):
        if epoch == 1:
            print("Freezing backbone")
            freeze_backbone(model)

        # --- Train ---
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)            
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

        train_loss = running_loss / total
        train_acc  = correct / total

        # --- Validate ---
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)                
                outputs = model(images)
                loss = loss_fn(outputs, labels)
                v_loss += loss.item() * images.size(0)
                preds = outputs.argmax(dim=1)
                    
                v_correct += (preds == labels).sum().item()
                v_total += images.size(0)
                    
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss = v_loss / v_total
        val_acc  = v_correct / v_total

        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("Accuracy", {"train": train_acc, "val": val_acc}, epoch)

        print(f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
                
            os.makedirs(f"{cfg['paths']['checkpoints_dir']}/{exp_cfg['name']}", exist_ok=True)
            save_model(model, target_dir=f"{cfg['paths']['checkpoints_dir']}/{exp_cfg['name']}", model_name=f"best_{BACKBONE}.pth")

    print(f"Best val accuracy: {best_val_acc:.4f}")
    writer.add_hparams({"best_val_acc": best_val_acc}, {"best_val_acc": best_val_acc}) # Simplified for compatibility
    
    writer.close()

if __name__ == "__main__":
    main()
