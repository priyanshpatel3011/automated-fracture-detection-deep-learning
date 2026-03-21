"""
evaluate.py - Evaluate trained fracture detection model
Usage:
  python evaluate.py --model_path models/best_resnet18_model.pth
  python evaluate.py --model_path models/best_efficientnet_model.pth --model_name efficientnet
"""

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, ConfusionMatrixDisplay,
)

from models import get_model


CLASS_NAMES = ["Normal", "Pathology"]


def load_dataset_class(script_dir: str):
    import medmnist
    config_path = os.path.join(script_dir, "dataset_config.txt")
    if os.path.exists(config_path):
        with open(config_path) as f:
            dataset_name = f.read().strip().splitlines()[0]
        cls = getattr(medmnist, dataset_name, None)
        if cls is not None:
            return cls
    for name in ("PneumoniaMNIST", "ChestMNIST", "BreastMNIST"):
        cls = getattr(medmnist, name, None)
        if cls is not None:
            return cls
    print("ERROR: No dataset found. Run: python download_data.py")
    sys.exit(1)


def get_test_loader(data_dir: str, batch_size: int = 64):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    DatasetClass = load_dataset_class(script_dir)
    tf = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    ds = DatasetClass(split="test", transform=tf, download=True, root=data_dir)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def run_inference(model, loader, device):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            # Binarize: 1 if ANY pathology present
            if labels.dim() > 1:
                labels = (labels.sum(dim=1) > 0).long()
            else:
                labels = labels.squeeze().long()
            logits = model(images)
            probs  = torch.softmax(logits, dim=1)
            preds  = logits.argmax(dim=1).cpu().numpy()
            all_labels.extend(labels.numpy())
            all_preds.extend(preds)
            all_probs.extend(probs[:, 1].cpu().numpy())   # P(pathology)
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def plot_results(y_true, y_pred, y_prob, model_name: str, save_dir: str):
    fig = plt.figure(figsize=(16, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # 1. Confusion matrix
    ax1 = fig.add_subplot(gs[0])
    cm  = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax1, colorbar=False, cmap="Blues")
    ax1.set_title("Confusion Matrix", fontsize=13, fontweight="bold")

    # 2. ROC curve
    ax2  = fig.add_subplot(gs[1])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    ax2.plot(fpr, tpr, lw=2, color="#0077b6", label=f"AUC = {roc_auc:.3f}")
    ax2.plot([0,1],[0,1],"--", color="gray", lw=1)
    ax2.fill_between(fpr, tpr, alpha=0.1, color="#0077b6")
    ax2.set_xlabel("False Positive Rate"); ax2.set_ylabel("True Positive Rate")
    ax2.set_title("ROC Curve", fontsize=13, fontweight="bold")
    ax2.legend(loc="lower right"); ax2.grid(True, alpha=0.3)

    # 3. Metrics bar chart
    ax3 = fig.add_subplot(gs[2])
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
    tn, fp, fn, tp = cm.ravel()
    sensitivity  = tp / (tp + fn)
    specificity  = tn / (tn + fp)
    metrics = {
        "Accuracy":    report["accuracy"],
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "F1 (Path.)":  report["Pathology"]["f1-score"],
        "AUC-ROC":     roc_auc,
    }
    colors = ["#0077b6","#00b4d8","#90e0ef","#023e8a","#03045e"]
    bars = ax3.bar(metrics.keys(), [v*100 for v in metrics.values()], color=colors, alpha=0.85)
    ax3.set_ylim(0, 115); ax3.set_ylabel("Score (%)")
    ax3.set_title("Performance Metrics", fontsize=13, fontweight="bold")
    ax3.tick_params(axis="x", rotation=15)
    for bar, val in zip(bars, metrics.values()):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                 f"{val*100:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.suptitle(f"Fracture Detection — {model_name} Evaluation", fontsize=14, fontweight="bold", y=1.02)
    out_path = os.path.join(save_dir, f"{model_name}_evaluation.png")
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Evaluation plot saved → {out_path}")
    return metrics, report


def main():
    parser = argparse.ArgumentParser(description="Evaluate fracture detection model")
    parser.add_argument("--model_path",  type=str, required=True,          help="Path to .pth file")
    parser.add_argument("--model_name",  type=str, default="resnet18",     help="resnet18 | efficientnet")
    parser.add_argument("--data_dir",    type=str, default="data")
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*55}")
    print(f"  Bone Fracture Detection — Evaluation")
    print(f"  Model path : {args.model_path}")
    print(f"  Device     : {device}")
    print(f"{'='*55}\n")

    # Load model
    model = get_model(args.model_name).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    print("  Model loaded ✓")

    # Load test data
    test_loader = get_test_loader(args.data_dir)
    print(f"  Test samples: {len(test_loader.dataset)}\n")

    # Run inference
    y_true, y_pred, y_prob = run_inference(model, test_loader, device)

    # Print classification report
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # Compute & print additional metrics
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    print(f"  Sensitivity (Recall for Fracture) : {sensitivity*100:.2f}%")
    print(f"  Specificity (Recall for Normal)   : {specificity*100:.2f}%")
    print(f"  AUC-ROC                           : {roc_auc:.4f}")

    # Save plots
    name = os.path.splitext(os.path.basename(args.model_path))[0]
    metrics, _ = plot_results(y_true, y_pred, y_prob, name, args.results_dir)

    print(f"\n{'='*55}")
    print(f"  ✅ Evaluation complete!")
    print(f"  Next: python visualize.py --model_path {args.model_path}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()