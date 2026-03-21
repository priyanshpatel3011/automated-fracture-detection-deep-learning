"""
train.py - Train fracture detection model
Usage:
  python train.py --model resnet18 --epochs 50
  python train.py --model efficientnet --epochs 30 --batch_size 32 --lr 0.0005
"""

import argparse
import os
import sys
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from tqdm import tqdm

from models import get_model


# ─── Helpers ────────────────────────────────────────────────────────────────

def load_dataset_class():
    """
    Read dataset_config.txt written by download_data.py.
    Falls back to trying PneumoniaMNIST -> ChestMNIST -> BreastMNIST
    so training works even if you skipped download_data.py.
    """
    import medmnist

    # Try reading config saved by download_data.py
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_config.txt")
    if os.path.exists(config_path):
        with open(config_path) as f:
            lines = f.read().strip().splitlines()
        dataset_name = lines[0].strip()
        cls = getattr(medmnist, dataset_name, None)
        if cls is not None:
            print(f"  Dataset (from config): {dataset_name}")
            return cls, dataset_name

    # Fallback: try in order
    for name in ("PneumoniaMNIST", "ChestMNIST", "BreastMNIST"):
        cls = getattr(medmnist, name, None)
        if cls is not None:
            print(f"  Dataset (auto-detected): {name}")
            return cls, name

    print("ERROR: No compatible medmnist dataset found. Run: python download_data.py")
    sys.exit(1)


def get_dataloaders(data_dir: str, batch_size: int):
    DatasetClass, dataset_name = load_dataset_class()

    train_tf = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    train_ds = DatasetClass(split="train", transform=train_tf, download=True, root=data_dir)
    val_ds   = DatasetClass(split="val",   transform=val_tf,   download=True, root=data_dir)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    return train_loader, val_loader


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for images, labels in tqdm(loader, leave=False, desc="train" if train else "val "):
            images = images.to(device)
            # ChestMNIST: labels shape (B, 14) — binarize: 1 if ANY pathology present
            if labels.dim() > 1:
                labels = (labels.sum(dim=1) > 0).long().to(device)
            else:
                labels = labels.squeeze().long().to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def save_training_plot(history: dict, save_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train", marker="o", ms=3)
    axes[0].plot(history["val_loss"],   label="Val",   marker="o", ms=3)
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(True)

    axes[1].plot([a*100 for a in history["train_acc"]], label="Train", marker="o", ms=3)
    axes[1].plot([a*100 for a in history["val_acc"]],   label="Val",   marker="o", ms=3)
    axes[1].set_title("Accuracy (%)"); axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Training plot saved → {save_path}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train fracture detection model")
    parser.add_argument("--model",      type=str,   default="resnet18",    help="resnet18 | efficientnet")
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch_size", type=int,   default=64)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--patience",   type=int,   default=10,            help="early stopping patience")
    parser.add_argument("--data_dir",   type=str,   default="data")
    parser.add_argument("--models_dir", type=str,   default="models")
    parser.add_argument("--results_dir",type=str,   default="results")
    args = parser.parse_args()

    os.makedirs(args.models_dir,  exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*55}")
    print(f"  Chest X-ray Pathology Detection — Training")
    print(f"  Dataset    : ChestMNIST (binary: normal vs pathology)")
    print(f"  Model      : {args.model}")
    print(f"  Device     : {device}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  LR         : {args.lr}")
    print(f"{'='*55}\n")

    # Data
    train_loader, val_loader = get_dataloaders(args.data_dir, args.batch_size)
    print(f"  Train batches: {len(train_loader)} | Val batches: {len(val_loader)}\n")

    # Model
    model = get_model(args.model).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    patience_counter = 0
    best_model_path = os.path.join(args.models_dir, f"best_{args.model}_model.pth")

    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t_loss, t_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        v_loss, v_acc = run_epoch(model, val_loader,   criterion, optimizer, device, train=False)
        scheduler.step()

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)

        flag = ""
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), best_model_path)
            patience_counter = 0
            flag = "  ← best"
        else:
            patience_counter += 1

        print(f"Epoch {epoch:03d}/{args.epochs}  "
              f"loss: {t_loss:.4f}/{v_loss:.4f}  "
              f"acc: {t_acc*100:.1f}%/{v_acc*100:.1f}%"
              f"{flag}")

        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch} (patience={args.patience})")
            break

    elapsed = time.time() - start
    print(f"\n{'='*55}")
    print(f"  Training complete in {elapsed/60:.1f} min")
    print(f"  Best val accuracy : {best_val_acc*100:.2f}%")
    print(f"  Model saved       → {best_model_path}")

    # Save history & plot
    hist_path = os.path.join(args.results_dir, f"{args.model}_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    plot_path = os.path.join(args.results_dir, f"{args.model}_training_curves.png")
    save_training_plot(history, plot_path)
    print(f"  History saved     → {hist_path}")
    print(f"{'='*55}\n")
    print(f"✅ Next: python evaluate.py --model_path {best_model_path}")


if __name__ == "__main__":
    main()
