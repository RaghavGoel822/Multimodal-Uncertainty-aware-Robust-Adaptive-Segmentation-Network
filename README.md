# 🧠 MURAS-Net

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white) ![MONAI](https://img.shields.io/badge/MONAI-%232496ED.svg?style=for-the-badge&logo=Medical&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-%23FE4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white) 

**Multimodal Uncertainty-aware Robust Adaptive Segmentation Network**

A state-of-the-art Deep Learning framework designed specifically for **Brain Tumour Segmentation** using 3D MRI data (BraTS dataset). Designed for real-world clinical environments where medical imaging data is often incomplete or imperfect.

---

## ✨ Key Features

Unlike standard U-Nets, MURAS-Net is engineered for **robustness** and **trust**:

- 🛡️ **Modality Robustness:** Employs independent encoders for each MRI sequence (T1, T1c, T2, FLAIR) to prevent "feature contamination." If a scan protocol is missing in the hospital, the model seamlessly adapts using **Attention Fusion** without crashing or severely degrading.
- 📉 **Uncertainty Awareness:** Medical AI shouldn't just guess silently. Using MC-Dropout (Monte Carlo Dropout), MURAS-Net dynamically flags regions of the brain where its segmentation predictions are less reliable, signaling the need for physician review.
- 🧬 **Advanced 3D Architecture:** Built on a 3D Multi-Encoder U-Net backbone, capturing deep spatial context across volumetric MRI scans.
- 🎛️ **Streamlit GUI:** Includes an interactive web app for visualizing 3D slices, model predictions, and uncertainty heatmaps.

---

## 🏗️ Architecture

1. **Independent Modality Encoders:** Each MRI channel (T1, T1c, T2, FLAIR) processes features independently (`muras_net.py`).
2. **Attention Fusion:** Actively zero-outs missing modalities and normalizes active features, dynamically merging the encodings (`layers.py`).
3. **Bottleneck MC-Dropout:** Maintained during active inference to sample different network states, calculating predictive variance (`decoder.py`).
4. **Decoder:** Reconstructs the fused spatial map into the final multi-class tumor segmentation mask.

---

## 🛠️ Usage & Setup

### Requirements

Ensure you have Python 3.9+ installed.

```bash
# Clone the repository
git clone https://github.com/yourusername/MURAS-Net.git
cd MURAS-Net

# Setup the environment (Windows)
setup_env.bat

# Or manually install dependencies
pip install -r requirements.txt
```

### Core Dependencies
- `torch>=2.0.0`
- `torchvision>=0.15.0`
- `monai>=1.3.0`
- `nibabel>=5.1.0`
- `streamlit>=1.28.0`

### Running the Project

**1. Training**
Located in the `training/` directory. The data loader utilizes **Random Modality Dropout** to artificially zero-out channels during training, forcing the network to learn robust feature extraction from incomplete data subsets.

**2. Inference & GUI**
Launch the clinical visualization dashboard:
```bash
streamlit run app/main.py
```

**3. Generate Technical Reports**
Generate an automated PDF summarizing model confidence and inference metrics:
```bash
python generate_report.py
```

---

## 🔬 Dataset (BraTS)

This model is trained on the Multimodal Brain Tumor Segmentation Challenge (BraTS) dataset. 
- **Preprocessing:** Includes Z-Score Normalization (to unify MRI intensity across scanners) and spatial cropping.
- **Evaluation Metrics:** Evaluated primarily using the Dice Similarity Coefficient (DSC) and Hausdorff Distance.

---

## 📜 License & Citation

When using this codebase in your research, please ensure you cite the relevant BraTS dataset papers. Feel free to open issues or submit pull requests for architecture improvements!
