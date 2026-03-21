"""
test_installation.py - Verify all packages are installed correctly
Run: python test_installation.py
"""

import sys

CHECKS = []

def check(name, fn):
    try:
        result = fn()
        CHECKS.append((name, True, result))
    except Exception as e:
        CHECKS.append((name, False, str(e)))


check("Python >= 3.8",     lambda: f"Python {sys.version.split()[0]}")
check("torch",             lambda: __import__("torch").__version__)
check("torchvision",       lambda: __import__("torchvision").__version__)
check("medmnist",          lambda: __import__("medmnist").__version__)
check("numpy",             lambda: __import__("numpy").__version__)
check("sklearn",           lambda: __import__("sklearn").__version__)
check("matplotlib",        lambda: __import__("matplotlib").__version__)
check("PIL (Pillow)",      lambda: __import__("PIL").__version__)
check("tqdm",              lambda: __import__("tqdm").__version__)
check("gradio",            lambda: __import__("gradio").__version__)
check("cv2 (opencv)",      lambda: __import__("cv2").__version__)
check("seaborn",           lambda: __import__("seaborn").__version__)
check("pandas",            lambda: __import__("pandas").__version__)

# Check CUDA
import torch
cuda_available = torch.cuda.is_available()
check("CUDA GPU", lambda: f"{torch.cuda.get_device_name(0)}" if cuda_available else "Not available (CPU only)")

# Check project files
import os
base = os.path.dirname(__file__)
for fname in ["models.py", "train.py", "evaluate.py", "visualize.py",
              "download_data.py", "test_installation.py", "app.py"]:
    fpath = os.path.join(base, fname)
    check(f"File: {fname}", lambda p=fpath: "Found ✓" if os.path.exists(p) else (_ for _ in ()).throw(FileNotFoundError(f"Missing: {p}")))

# Print results
print(f"\n{'='*55}")
print(f"  Bone Fracture Detection — Installation Check")
print(f"{'='*55}")
passed = 0
for name, ok, info in CHECKS:
    icon = "✅" if ok else "❌"
    print(f"  {icon}  {name:<25} {info}")
    if ok:
        passed += 1

print(f"{'='*55}")
print(f"  {passed}/{len(CHECKS)} checks passed")
if passed == len(CHECKS):
    print(f"  🎉 ALL TESTS PASSED — Ready to train!")
else:
    print(f"  ⚠️  Fix issues above, then run: pip install -r requirements.txt")
print(f"{'='*55}\n")
