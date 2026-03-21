import { useState } from "react";

const steps = [
  {
    id: 1,
    title: "Install Dependencies",
    icon: "📦",
    command: "pip install -r requirements.txt",
    description: "Installs PyTorch, MedMNIST, Gradio, scikit-learn, matplotlib and 10+ other packages.",
    time: "2–5 min",
    file: "requirements.txt",
    tips: ["Use a virtual environment: python -m venv venv && source venv/bin/activate", "If on Windows: venv\\Scripts\\activate"],
  },
  {
    id: 2,
    title: "Verify Installation",
    icon: "✅",
    command: "python test_installation.py",
    description: "Checks all packages, project files, and CUDA availability. All 16 checks should pass.",
    time: "< 1 min",
    file: "test_installation.py",
    tips: ["If any check fails, run pip install -r requirements.txt again", "CUDA not required — CPU works fine"],
  },
  {
    id: 3,
    title: "Download Dataset",
    icon: "📥",
    command: "python download_data.py",
    description: "Downloads FractureMNIST from MedMNIST v2 — 1,370 X-ray images (train/val/test splits).",
    time: "2–3 min",
    file: "download_data.py",
    tips: ["Auto-downloads to data/ folder", "Manual fallback: https://zenodo.org/record/6496656"],
  },
  {
    id: 4,
    title: "Train the Model",
    icon: "🧠",
    command: "python train.py --model resnet18 --epochs 50",
    description: "Fine-tunes ResNet-18 on FractureMNIST with early stopping, LR scheduling, and training plots.",
    time: "15–120 min",
    file: "train.py",
    tips: [
      "GPU speeds this up 5–10×",
      "Reduce memory: --batch_size 16",
      "Quick test: --epochs 10",
      "Try EfficientNet: --model efficientnet",
    ],
  },
  {
    id: 5,
    title: "Evaluate Performance",
    icon: "📊",
    command: "python evaluate.py --model_path models/best_resnet18_model.pth",
    description: "Generates confusion matrix, ROC curve, sensitivity/specificity, and AUC-ROC on the test set.",
    time: "< 1 min",
    file: "evaluate.py",
    tips: ["Results saved to results/", "Expected accuracy: 85–92%", "Expected AUC-ROC: 0.90–0.96"],
  },
  {
    id: 6,
    title: "Generate Grad-CAM",
    icon: "🔥",
    command: "python visualize.py --model_path models/best_resnet18_model.pth --num_samples 20",
    description: "Creates Grad-CAM heatmaps showing exactly where the AI looks to detect fractures.",
    time: "1–2 min",
    file: "visualize.py",
    tips: ["Output: 4-panel grid (original → processed → heatmap → overlay)", "Individual images in results/gradcam_individual/"],
  },
  {
    id: 7,
    title: "Launch Web Interface",
    icon: "🌐",
    command: "python app.py --model_path models/best_resnet18_model.pth",
    description: "Starts interactive Gradio app. Drag & drop any X-ray image for real-time AI analysis + heatmap.",
    time: "instant",
    file: "app.py",
    tips: [
      "Opens at http://localhost:7860",
      "Share publicly: --share flag",
      "Works on mobile too!",
    ],
  },
];

const metrics = [
  { label: "Accuracy", value: "85–92%", color: "#0077b6" },
  { label: "Sensitivity", value: "88–95%", color: "#00b4d8" },
  { label: "Specificity", value: "85–90%", color: "#023e8a" },
  { label: "AUC-ROC", value: "0.90–0.96", color: "#03045e" },
];

const files = [
  { name: "models.py", desc: "ResNet-18 & EfficientNet architectures", icon: "🏗️" },
  { name: "train.py", desc: "Training loop with early stopping & LR schedule", icon: "🧠" },
  { name: "evaluate.py", desc: "Confusion matrix, ROC, classification report", icon: "📊" },
  { name: "visualize.py", desc: "Grad-CAM heatmap generation", icon: "🔥" },
  { name: "download_data.py", desc: "FractureMNIST auto-download", icon: "📥" },
  { name: "test_installation.py", desc: "Dependency & file checker", icon: "✅" },
  { name: "app.py", desc: "Gradio interactive web interface", icon: "🌐" },
  { name: "requirements.txt", desc: "All Python dependencies", icon: "📦" },
];

export default function App() {
  const [active, setActive] = useState(null);
  const [copied, setCopied] = useState(null);

  const copyCmd = (cmd, id) => {
    navigator.clipboard.writeText(cmd);
    setCopied(id);
    setTimeout(() => setCopied(null), 1500);
  };

  return (
    <div style={{ fontFamily: "'Segoe UI', sans-serif", background: "#0d1117", minHeight: "100vh", color: "#c9d1d9", padding: "24px 16px" }}>
      <div style={{ maxWidth: 860, margin: "0 auto" }}>

        {/* Header */}
        <div style={{ textAlign: "center", marginBottom: 32 }}>
          <div style={{ fontSize: 48, marginBottom: 8 }}>🦴</div>
          <h1 style={{ color: "#58a6ff", fontSize: 26, fontWeight: 700, margin: 0 }}>Bone Fracture Detection</h1>
          <p style={{ color: "#8b949e", margin: "6px 0 0" }}>CSC 581B · University of Victoria · Priyanshkumar Patel</p>
          <div style={{ display: "flex", justifyContent: "center", gap: 8, marginTop: 12, flexWrap: "wrap" }}>
            {["ResNet-18", "EfficientNet", "Grad-CAM", "FractureMNIST", "Gradio"].map(t => (
              <span key={t} style={{ background: "#161b22", border: "1px solid #30363d", borderRadius: 20, padding: "3px 10px", fontSize: 12, color: "#79c0ff" }}>{t}</span>
            ))}
          </div>
        </div>

        {/* Expected Metrics */}
        <div style={{ background: "#161b22", border: "1px solid #30363d", borderRadius: 12, padding: 16, marginBottom: 28 }}>
          <h2 style={{ color: "#f0f6fc", fontSize: 14, fontWeight: 600, margin: "0 0 12px", textTransform: "uppercase", letterSpacing: 1 }}>📈 Expected Results</h2>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
            {metrics.map(m => (
              <div key={m.label} style={{ background: "#0d1117", borderRadius: 8, padding: "10px 6px", textAlign: "center", border: `1px solid ${m.color}33` }}>
                <div style={{ fontSize: 18, fontWeight: 700, color: "#58a6ff" }}>{m.value}</div>
                <div style={{ fontSize: 11, color: "#8b949e", marginTop: 2 }}>{m.label}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Steps */}
        <h2 style={{ color: "#f0f6fc", fontSize: 14, fontWeight: 600, textTransform: "uppercase", letterSpacing: 1, marginBottom: 14 }}>🚀 Step-by-Step Workflow</h2>
        <div style={{ display: "flex", flexDirection: "column", gap: 10, marginBottom: 28 }}>
          {steps.map(s => (
            <div key={s.id}
              onClick={() => setActive(active === s.id ? null : s.id)}
              style={{ background: active === s.id ? "#161b22" : "#0d1117", border: `1px solid ${active === s.id ? "#58a6ff" : "#30363d"}`, borderRadius: 10, cursor: "pointer", overflow: "hidden", transition: "all 0.15s" }}>
              <div style={{ display: "flex", alignItems: "center", padding: "12px 16px", gap: 12 }}>
                <div style={{ width: 28, height: 28, borderRadius: "50%", background: "#161b22", border: "1px solid #30363d", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 13, fontWeight: 700, color: "#58a6ff", flexShrink: 0 }}>{s.id}</div>
                <span style={{ fontSize: 18 }}>{s.icon}</span>
                <span style={{ fontWeight: 600, color: "#f0f6fc", flex: 1 }}>{s.title}</span>
                <span style={{ fontSize: 11, color: "#8b949e", background: "#161b22", padding: "2px 8px", borderRadius: 10, border: "1px solid #30363d" }}>⏱ {s.time}</span>
                <span style={{ color: "#8b949e", fontSize: 12 }}>{active === s.id ? "▲" : "▼"}</span>
              </div>

              {active === s.id && (
                <div style={{ padding: "0 16px 16px" }}>
                  <p style={{ color: "#8b949e", fontSize: 13, margin: "0 0 12px" }}>{s.description}</p>

                  {/* Command */}
                  <div style={{ background: "#010409", border: "1px solid #30363d", borderRadius: 8, padding: "10px 14px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                    <code style={{ color: "#79c0ff", fontSize: 13, flex: 1, wordBreak: "break-all" }}>{s.command}</code>
                    <button
                      onClick={e => { e.stopPropagation(); copyCmd(s.command, s.id); }}
                      style={{ background: copied === s.id ? "#238636" : "#21262d", color: "#c9d1d9", border: "1px solid #30363d", borderRadius: 6, padding: "4px 10px", cursor: "pointer", fontSize: 12, flexShrink: 0 }}>
                      {copied === s.id ? "✓ Copied" : "Copy"}
                    </button>
                  </div>

                  {/* Tips */}
                  <div style={{ marginTop: 10 }}>
                    <div style={{ fontSize: 12, color: "#8b949e", marginBottom: 5 }}>💡 Tips:</div>
                    {s.tips.map((tip, i) => (
                      <div key={i} style={{ fontSize: 12, color: "#6e7681", paddingLeft: 12, marginBottom: 3 }}>• {tip}</div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ))}
        </div>

        {/* Files */}
        <h2 style={{ color: "#f0f6fc", fontSize: 14, fontWeight: 600, textTransform: "uppercase", letterSpacing: 1, marginBottom: 14 }}>📂 Project Files</h2>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: 8, marginBottom: 28 }}>
          {files.map(f => (
            <div key={f.name} style={{ background: "#161b22", border: "1px solid #30363d", borderRadius: 8, padding: "10px 14px", display: "flex", gap: 10, alignItems: "flex-start" }}>
              <span style={{ fontSize: 18 }}>{f.icon}</span>
              <div>
                <code style={{ color: "#79c0ff", fontSize: 12, display: "block" }}>{f.name}</code>
                <div style={{ fontSize: 11, color: "#8b949e", marginTop: 2 }}>{f.desc}</div>
              </div>
            </div>
          ))}
        </div>

        {/* Quick Start Box */}
        <div style={{ background: "#0f2a1a", border: "1px solid #238636", borderRadius: 12, padding: 16 }}>
          <h3 style={{ color: "#3fb950", margin: "0 0 10px", fontSize: 14 }}>⚡ Quick Start (4 commands)</h3>
          {[
            "pip install -r requirements.txt",
            "python download_data.py",
            "python train.py --model resnet18 --epochs 50",
            "python app.py --model_path models/best_resnet18_model.pth",
          ].map((cmd, i) => (
            <div key={i} style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 8 }}>
              <span style={{ color: "#3fb950", fontSize: 12, width: 16, flexShrink: 0 }}>{i + 1}.</span>
              <code style={{ color: "#79c0ff", fontSize: 12, flex: 1, background: "#010409", padding: "5px 10px", borderRadius: 6, border: "1px solid #30363d" }}>{cmd}</code>
              <button
                onClick={() => copyCmd(cmd, `qs-${i}`)}
                style={{ background: copied === `qs-${i}` ? "#238636" : "#21262d", color: "#c9d1d9", border: "1px solid #30363d", borderRadius: 6, padding: "3px 8px", cursor: "pointer", fontSize: 11, flexShrink: 0 }}>
                {copied === `qs-${i}` ? "✓" : "Copy"}
              </button>
            </div>
          ))}
          <p style={{ color: "#8b949e", fontSize: 11, margin: "10px 0 0" }}>⚕️ For educational/research use only. Not for clinical diagnosis.</p>
        </div>

      </div>
    </div>
  );
}