"""
visualize.py - Generate Grad-CAM heatmap visualizations
Usage:
  python visualize.py --model_path models/best_resnet18_model.pth
  python visualize.py --model_path models/best_resnet18_model.pth --num_samples 20
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image

from models import get_model


CLASS_NAMES = ["Normal", "Pathology"]


# ─── Grad-CAM ────────────────────────────────────────────────────────────────

class GradCAM:
    """Gradient-weighted Class Activation Mapping for CNNs."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None) -> np.ndarray:
        self.model.zero_grad()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        score = output[0, class_idx]
        score.backward()

        pooled_grads = self.gradients.mean(dim=[2, 3], keepdim=True)   # (1, C, 1, 1)
        weighted_act = (pooled_grads * self.activations).sum(dim=1)    # (1, H, W)
        cam = F.relu(weighted_act).squeeze()                           # squeeze to 2D

        # Ensure cam is always a 2D array even if spatial dims are 1x1
        if cam.dim() == 0:
            cam = cam.unsqueeze(0).unsqueeze(0)  # (1,1)
        elif cam.dim() == 1:
            cam = cam.unsqueeze(0)               # (1, W)

        cam = cam.cpu().numpy()

        # Safe normalization — avoid divide by zero
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam  # always a 2D np.ndarray


def get_target_layer(model, model_name: str):
    if model_name == "resnet18":
        return model.base.layer4[-1].conv2
    elif model_name in ("efficientnet", "efficientnet_b0"):
        return model.base.features[-1][0]
    raise ValueError(f"No target layer defined for model: {model_name}")


# ─── Plotting ─────────────────────────────────────────────────────────────────

def plot_gradcam_grid(samples, save_path: str):
    """Plot a 4-panel grid: original | processed | Grad-CAM | overlay."""
    n = len(samples)
    fig, axes = plt.subplots(n, 4, figsize=(14, n * 3.2))
    if n == 1:
        axes = [axes]

    headers = ["Original X-ray", "Processed (28×28)", "Grad-CAM Heatmap", "Overlay"]
    for col, h in enumerate(headers):
        axes[0][col].set_title(h, fontsize=10, fontweight="bold", pad=6)

    for row, (orig_img, proc_img, cam, pred, true, conf) in enumerate(samples):
        # Panel 1 — original
        axes[row][0].imshow(orig_img, cmap="gray")
        axes[row][0].axis("off")

        # Panel 2 — processed
        axes[row][1].imshow(proc_img, cmap="gray")
        axes[row][1].axis("off")

        # Panel 3 — Grad-CAM
        heatmap = cm.jet(cam)[..., :3]
        axes[row][2].imshow(cam, cmap="jet", vmin=0, vmax=1)
        axes[row][2].axis("off")

        # Panel 4 — overlay
        proc_rgb = np.stack([proc_img]*3, axis=-1)
        overlay = 0.5 * proc_rgb + 0.5 * heatmap
        axes[row][3].imshow(np.clip(overlay, 0, 1))
        axes[row][3].axis("off")

        # Row label
        correct = pred == true
        color   = "#2d6a4f" if correct else "#d62828"
        label   = (f"Pred: {CLASS_NAMES[pred]} ({conf*100:.1f}%)  "
                   f"True: {CLASS_NAMES[true]}  {'✓' if correct else '✗'}")
        axes[row][0].set_ylabel(label, fontsize=8, color=color, rotation=0,
                                labelpad=5, ha="right", va="center")

    plt.suptitle("Grad-CAM Visualizations — Bone Fracture Detection",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Grad-CAM visualizations for fracture detection")
    parser.add_argument("--model_path",  type=str, required=True)
    parser.add_argument("--model_name",  type=str, default="resnet18")
    parser.add_argument("--num_samples", type=int, default=8,  help="Samples to visualize (max 20)")
    parser.add_argument("--data_dir",    type=str, default="data")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--split",       type=str, default="test")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*55}")
    print(f"  Bone Fracture Detection — Grad-CAM Visualization")
    print(f"  Model    : {args.model_path}")
    print(f"  Samples  : {args.num_samples}")
    print(f"{'='*55}\n")

    # Load model
    model = get_model(args.model_name).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    target_layer = get_target_layer(model, args.model_name)
    gradcam = GradCAM(model, target_layer)

    # Load data — auto-detect dataset from dataset_config.txt
    import medmnist as _medmnist
    _config = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_config.txt")
    _ds_name = None
    if os.path.exists(_config):
        _ds_name = open(_config).read().strip().splitlines()[0]
    if _ds_name is None or not hasattr(_medmnist, _ds_name):
        for _n in ("PneumoniaMNIST", "ChestMNIST", "BreastMNIST"):
            if hasattr(_medmnist, _n):
                _ds_name = _n
                break
    DatasetClass = getattr(_medmnist, _ds_name)
    raw_ds = DatasetClass(split=args.split, download=True, root=args.data_dir)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    n = min(args.num_samples, len(raw_ds), 20)
    indices = np.random.choice(len(raw_ds), n, replace=False)

    samples = []
    for idx in indices:
        pil_img, label = raw_ds[idx]
        np_img  = np.array(pil_img).astype(np.float32) / 255.0

        inp = tf(pil_img).unsqueeze(0).to(device)
        inp.requires_grad_(True)

        with torch.enable_grad():
            cam = gradcam.generate(inp)

        # Upsample CAM to 28×28
        cam = np.ascontiguousarray(cam, dtype=np.float32)   # ensure 2D contiguous float32
        if cam.ndim == 1:
            cam = cam[np.newaxis, :]                         # edge case: make 2D
        cam_t  = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0)
        cam_up = F.interpolate(cam_t, size=(28, 28), mode="bilinear", align_corners=False)
        cam_up = cam_up.squeeze().numpy()

        with torch.no_grad():
            out  = model(inp)
            prob = torch.softmax(out, dim=1)[0]
            pred = out.argmax(dim=1).item()
            conf = prob[pred].item()

        # Binarize label (handles both single-label and multi-label datasets)
        if hasattr(label, '__len__') and len(label) > 1:
            true_label = int((label.sum() > 0))
        else:
            true_label = int(label.item()) if hasattr(label, 'item') else int(label)
        samples.append((np_img, np_img, cam_up, pred, true_label, conf))

    # Save grid
    out_path = os.path.join(args.results_dir, f"gradcam_{args.model_name}_{args.split}.png")
    plot_gradcam_grid(samples, out_path)
    print(f"  Grad-CAM grid saved → {out_path}")

    # Also save individual files
    indiv_dir = os.path.join(args.results_dir, "gradcam_individual")
    os.makedirs(indiv_dir, exist_ok=True)
    for i, (orig, proc, cam, pred, true, conf) in enumerate(samples):
        fig, axes = plt.subplots(1, 4, figsize=(12, 3))
        for ax, img, title, kwargs in [
            (axes[0], orig, "Original",    {"cmap": "gray"}),
            (axes[1], proc, "Processed",   {"cmap": "gray"}),
            (axes[2], cam,  "Grad-CAM",    {"cmap": "jet", "vmin": 0, "vmax": 1}),
            (axes[3], np.clip(np.stack([proc]*3,-1)*0.5 + plt.cm.jet(cam)[..., :3]*0.5, 0, 1),
                       "Overlay", {}),
        ]:
            ax.imshow(img, **kwargs); ax.axis("off"); ax.set_title(title, fontsize=9)
        status = "CORRECT" if pred == true else "WRONG"
        fig.suptitle(f"Sample {i+1} | Pred: {CLASS_NAMES[pred]} ({conf*100:.1f}%) | "
                     f"True: {CLASS_NAMES[true]} | {status}", fontsize=10)
        fig.savefig(os.path.join(indiv_dir, f"sample_{i+1:02d}.png"), bbox_inches="tight", dpi=120)
        plt.close(fig)

    print(f"  Individual images saved → {indiv_dir}/")
    print(f"\n✅ Visualization complete! ({n} samples)")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()