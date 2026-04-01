import importlib
import sys

required_packages = [
    "torch",
    "torchvision",
    "monai",
    "nibabel",
    "numpy",
    "scipy",
    "streamlit",
    "matplotlib",
    "tqdm",
    "sklearn", # scikit-learn
    "weasyprint"
]

missing = []
installed = []

print(f"Checking {len(required_packages)} packages...")

for package in required_packages:
    try:
        importlib.import_module(package)
        installed.append(package)
    except ImportError:
        missing.append(package)

print("\n--- Results ---")
if installed:
    print(f"Installed: {', '.join(installed)}")
if missing:
    print(f"MISSING: {', '.join(missing)}")
    sys.exit(1)
else:
    print("All required packages are installed!")
    sys.exit(0)
