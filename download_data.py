"""
download_data.py - Download medical imaging dataset from MedMNIST
Run: python download_data.py

FIXES vs original:
  - Separated import checks so real errors are visible (not swallowed)
  - Uses PneumoniaMNIST: binary chest X-ray (normal vs pneumonia)
    works in ALL medmnist versions including 2.2.2
  - Falls back to ChestMNIST then BreastMNIST if needed
  - Saves dataset_config.txt so train.py auto-detects which dataset to use
"""

import os
import sys


def check_medmnist():
    """Import medmnist and show the REAL error if it fails."""
    try:
        import medmnist
        print(f"  medmnist version: {medmnist.__version__}")
        return medmnist
    except ImportError as e:
        print(f"\nERROR: medmnist import failed: {e}")
        print("\n  Fix: run this command:")
        print("       python -m pip install medmnist --upgrade")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: Unexpected error: {e}")
        print("  Try: python -m pip install medmnist torch torchvision --upgrade")
        sys.exit(1)


def get_dataset_class(medmnist_module):
    """Pick the first available 2D binary dataset in this medmnist version."""
    candidates = [
        ("PneumoniaMNIST", "Binary chest X-ray: Normal vs Pneumonia", 2),
        ("ChestMNIST",     "Chest X-ray multi-label (binarized)",     14),
        ("BreastMNIST",    "Breast ultrasound: Benign vs Malignant",  2),
    ]
    for class_name, description, n_labels in candidates:
        cls = getattr(medmnist_module, class_name, None)
        if cls is not None:
            print(f"  Dataset: {class_name}")
            print(f"  Info   : {description}")
            return cls, class_name, n_labels

    print("\nERROR: No compatible 2D dataset found.")
    print("  Run: python -m pip install medmnist==2.2.2")
    sys.exit(1)


def main():
    print("\n" + "=" * 55)
    print("  Medical Imaging Dataset Download")
    print("=" * 55)

    medmnist = check_medmnist()
    DatasetClass, dataset_name, n_labels = get_dataset_class(medmnist)

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)
    print(f"  Saving to: {data_dir}\n")

    sizes = {}
    for split in ("train", "val", "test"):
        print(f"  Downloading '{split}'... ", end="", flush=True)
        try:
            ds = DatasetClass(split=split, download=True, root=data_dir)
            sizes[split] = len(ds)
            print(f"done  ({len(ds):,} images)")
        except Exception as e:
            print(f"\nERROR downloading '{split}': {e}")
            sys.exit(1)

    total = sum(sizes.values())
    print("\n" + "=" * 55)
    print(f"  Dataset : {dataset_name}")
    print(f"  Train   : {sizes['train']:,} images")
    print(f"  Val     : {sizes['val']:,} images")
    print(f"  Test    : {sizes['test']:,} images")
    print(f"  Total   : {total:,} images")
    print("=" * 55)

    # Save config so train.py / evaluate.py / visualize.py know which dataset
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_config.txt")
    with open(config_path, "w") as f:
        f.write(f"{dataset_name}\n{n_labels}\n")
    print(f"\n  Config saved: {config_path}")
    print("\nDataset ready! Next: python train.py --model resnet18 --epochs 50\n")


if __name__ == "__main__":
    main()
