"""
app.py - Interactive Gradio web interface for bone fracture detection
Usage:
  python app.py
  python app.py --model_path models/best_resnet18_model.pth --model_name resnet18
"""

import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from models import get_model


CLASS_NAMES  = ["Normal", "Pathology"]
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Grad-CAM (same as visualize.py) ─────────────────────────────────────────

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._save_act)
        target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, m, i, o):  self.activations = o.detach()
    def _save_grad(self, m, gi, go): self.gradients = go[0].detach()

    def generate(self, inp, class_idx=None):
        self.model.zero_grad()
        out = self.model(inp)
        if class_idx is None:
            class_idx = out.argmax(dim=1).item()
        out[0, class_idx].backward()

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1)).squeeze()

        # Ensure always 2D — squeeze() collapses to scalar when spatial size is 1x1
        if cam.dim() == 0:
            cam = cam.unsqueeze(0).unsqueeze(0)
        elif cam.dim() == 1:
            cam = cam.unsqueeze(0)

        cam = cam.cpu().numpy()

        # Safe normalization — avoid divide by zero
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, out


def get_target_layer(model, name):
    if name == "resnet18":      return model.base.layer4[-1].conv2
    if "efficientnet" in name:  return model.base.features[-1][0]
    raise ValueError(f"Unknown model: {name}")


# ─── Inference ────────────────────────────────────────────────────────────────

TRANSFORM = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])


def analyze_image(pil_img: Image.Image, model, gradcam) -> tuple:
    """Run inference + Grad-CAM on a PIL image. Returns (result_fig, report_str)."""
    orig = np.array(pil_img.convert("L")).astype(np.float32) / 255.0

    inp = TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)
    inp.requires_grad_(True)

    with torch.enable_grad():
        cam, logits = gradcam.generate(inp)

    probs = torch.softmax(logits, dim=1)[0]
    pred  = logits.argmax(dim=1).item()
    conf  = probs[pred].item()
    prob_frac = probs[1].item()

    # Upsample CAM to 28×28
    cam = np.ascontiguousarray(cam, dtype=np.float32)
    if cam.ndim == 1:
        cam = cam[np.newaxis, :]
    cam_t  = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0)
    cam_up = F.interpolate(cam_t, size=(28, 28), mode="bilinear", align_corners=False)
    cam_up = cam_up.squeeze().numpy()

    # Build 4-panel figure
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    fig.patch.set_facecolor("#0d1117")

    titles = ["Original X-ray", "Processed (28×28)", "Grad-CAM Heatmap", "AI Overlay"]
    resized = np.array(pil_img.convert("L").resize((28, 28))).astype(np.float32) / 255.0

    for ax, img, title, kwargs in [
        (axes[0], orig,    titles[0], {"cmap": "gray"}),
        (axes[1], resized, titles[1], {"cmap": "gray"}),
        (axes[2], cam_up,  titles[2], {"cmap": "jet", "vmin": 0, "vmax": 1}),
        (axes[3], np.clip(np.stack([resized]*3, -1) * 0.5 +
                          cm.jet(cam_up)[..., :3] * 0.5, 0, 1),
                  titles[3], {}),
    ]:
        ax.imshow(img, **kwargs)
        ax.axis("off")
        ax.set_title(title, color="white", fontsize=9, fontweight="bold", pad=4)

    pred_color = "#ff4d4d" if pred == 1 else "#4dff91"
    fig.suptitle(
        f"Prediction: {CLASS_NAMES[pred]}  |  Confidence: {conf*100:.1f}%  |  "
        f"P(Fracture): {prob_frac*100:.1f}%",
        fontsize=12, fontweight="bold", color=pred_color, y=1.02,
    )
    plt.tight_layout()

    # Clinical interpretation
    if pred == 1:
        if conf >= 0.85:
            interp = ("⚠️ HIGH CONFIDENCE — Fracture detected with high certainty.\n"
                      "Immediate medical attention is strongly recommended.")
        elif conf >= 0.65:
            interp = ("⚠️ MODERATE CONFIDENCE — Possible fracture detected.\n"
                      "Further clinical evaluation is advised.")
        else:
            interp = ("ℹ️ LOW CONFIDENCE — Weak fracture signal detected.\n"
                      "Manual review recommended.")
    else:
        if conf >= 0.85:
            interp = "✅ HIGH CONFIDENCE — No fracture detected. Appears normal."
        else:
            interp = ("ℹ️ LOW CONFIDENCE — No clear fracture signal, but confidence is low.\n"
                      "Clinical review advised.")

    report = (
        f"{'─'*45}\n"
        f"  CLASS          : {CLASS_NAMES[pred]}\n"
        f"  CONFIDENCE     : {conf*100:.2f}%\n"
        f"  P(Normal)      : {probs[0].item()*100:.2f}%\n"
        f"  P(Fracture)    : {prob_frac*100:.2f}%\n"
        f"{'─'*45}\n"
        f"  INTERPRETATION :\n  {interp}\n"
        f"{'─'*45}\n"
        f"  ⚕️ FOR EDUCATIONAL USE ONLY.\n"
        f"  NOT for clinical diagnosis.\n"
        f"{'─'*45}"
    )

    return fig, report


# ─── Gradio UI ────────────────────────────────────────────────────────────────

def build_interface(model, gradcam):
    import gradio as gr

    def predict(image):
        if image is None:
            return None, "Please upload an X-ray image."
        pil = Image.fromarray(image).convert("L")
        fig, report = analyze_image(pil, model, gradcam)
        return fig, report

    with gr.Blocks(title="🦴 Bone Fracture Detection") as demo:
        gr.Markdown("""
# 🦴 Bone Fracture Detection — AI Analysis
**ResNet-18 + Grad-CAM | FractureMNIST | University of Victoria CSC 581B**

Upload an X-ray image → get instant AI analysis with explainable heatmaps.

> ⚕️ *For educational and research use only. Not for clinical diagnosis.*
""")
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(label="Upload X-ray Image", type="numpy", height=250)
                btn = gr.Button("🔍 Analyze Fracture", variant="primary", size="lg")
            with gr.Column(scale=2):
                out_fig    = gr.Plot(label="4-Panel Visualization")
                out_report = gr.Textbox(label="Clinical Report", lines=10, max_lines=15)

        btn.click(fn=predict, inputs=inp, outputs=[out_fig, out_report])
        inp.change(fn=predict, inputs=inp, outputs=[out_fig, out_report])

        gr.Markdown("""
**How to use:**
1. Drag & drop or click to upload a bone X-ray image
2. Click **Analyze Fracture** for instant AI assessment
3. Review the 4-panel visualization and clinical report
4. The Grad-CAM heatmap highlights where the AI is focusing

**Model:** ResNet-18 pretrained on ImageNet, fine-tuned on FractureMNIST  
**Dataset:** 1,370 X-ray images (MedMNIST v2)  
**Expected accuracy:** 85–92%
""")

    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path",  type=str, default=None)
    parser.add_argument("--model_name",  type=str, default="resnet18")
    parser.add_argument("--port",        type=int, default=7860)
    parser.add_argument("--share",       action="store_true", help="Create public link")
    args = parser.parse_args()

    print(f"\n{'='*55}")
    print(f"  Bone Fracture Detection — Web Interface")
    print(f"  Device: {DEVICE}")

    model = get_model(args.model_name).to(DEVICE)

    if args.model_path and os.path.exists(args.model_path):
        model.load_state_dict(torch.load(args.model_path, map_location=DEVICE))
        print(f"  Loaded weights: {args.model_path}")
    else:
        print(f"  ⚠️  No model weights found — using random weights for demo.")
        print(f"  Train first: python train.py --model {args.model_name} --epochs 50")

    model.eval()
    target_layer = get_target_layer(model, args.model_name)
    gradcam = GradCAM(model, target_layer)

    demo = build_interface(model, gradcam)
    print(f"  Starting at: http://localhost:{args.port}")
    print(f"{'='*55}\n")
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()