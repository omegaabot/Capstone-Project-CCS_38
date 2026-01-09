<p align="center">
  <img src="A_banner_image_showcases_the_title_Deepfake_Detec.png" alt="Deepfake Detection Banner" width="800"/>
</p>

<h1 align="center">🕵️‍♂️ Deepfake Detection using ResNet-18</h1>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.3.1-red?style=flat-square&logo=pytorch"/>
  <img src="https://img.shields.io/badge/Streamlit-1.39-brightgreen?style=flat-square&logo=streamlit"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square"/>
  <img src="https://img.shields.io/github/stars/omegaabot/deepfake-detection?style=social"/>
</p>

<p align="center">
  ⚡ Lightweight • 🎨 Elegant UI • 🤖 ResNet18-powered • 🚀 Fast Inference
</p>

---

## ✨ Features

✅ **ResNet-18** trained on Real/Fake dataset
✅ **ROC-AUC:** `0.9565` • **Accuracy:** `0.8887`
✅ Custom thresholding via `config.json`
✅ Clean, modern **Streamlit UI**
✅ Multi-file upload with confidence bars
✅ GPU-accelerated (RTX ready)
✅ One-command setup, ready for GitHub Pages

---

## 📁 Project Structure

```
Deepfake_Project/
│── app.py                # Streamlit Web App
│── train.py              # Training Script
│── test.py               # Evaluation with Progress Bar
│── infer.py              # Single Image Inference
│── config.json           # Best Thresholds
│── best_model.pth        # Trained Model
│── requirements.txt      # Core Dependencies
│── requirements-gpu.txt  # CUDA-enabled Torch
│── roc_test.png          # Test ROC Curve
│── Dataset/
│     ├── Train/
│     │     ├── real/
│     │     ├── fake/
│     ├── Validation/
│     └── Test/
```

---

## 🎨 Model Performance

---

## 🧱 Model Architecture

Below is the visualized architecture of the **ResNet-18** model used for deepfake detection.
It highlights convolutional layers, residual blocks, and the final classifier head.

<p align="center">
  <img src="resnet18_architecture.png" alt="ResNet-18 Architecture Diagram" width="800"/>
</p>

> 🔍 *ResNet-18 backbone pretrained on ImageNet with a 2-class (Real/Fake) classification head.*

---

## 🎨 Model Performance

### 🧾 ROC Curve (Test)

![ROC Curve](roc_test.png)

| Metric                 | Value  |
| :--------------------- | :----- |
| **Accuracy**           | 0.8887 |
| **AUC**                | 0.9565 |
| **Real Precision**     | 0.9644 |
| **Fake Recall**        | 0.9707 |
| **Total Test Samples** | 10,905 |

> 💡 *Excellent fake detection (97% recall) with conservative real classification—ideal for security-sensitive use.*

---

## ⚙️ Installation

### 🧰 1. Create Virtual Environment

```bash
python -m venv .venv
.venv\Scripts\activate  # On Windows
```

### 🧩 2. Install Core Dependencies

```bash
pip install -r requirements.txt
```

### ⚡ 3. Install GPU-Enabled PyTorch (RTX GPUs)

```bash
pip install -r requirements-gpu.txt --index-url https://download.pytorch.org/whl/cu118
```

---

## 🏋️ Train the Model

```bash
python train.py
```

💾 Saves best weights → `best_model.pth`

---

## 🧪 Evaluate on Test Set

```bash
python test.py
```

Displays:

* Progress bar
* Accuracy, AUC, Confusion Matrix
* ROC Curve (`roc_test.png`)

---

## 🔮 Inference on a Single Image

```bash
python infer.py path/to/image.jpg
```

Outputs:

```
image.jpg -> FAKE (P(fake)=0.8421)
```

---

## ⚖️ Threshold Configuration (`config.json`)

```json
{
  "threshold_f1": 0.42,
  "threshold_acc": 0.47,
  "threshold_recall97": 0.36,
  "note": "Threshold tuned for balanced real/fake detection."
}
```

📌 The Streamlit app automatically loads this threshold.

---

## 🌐 Run the Streamlit App

```bash
streamlit run app.py
```

### 🌈 Features

* Drag-and-drop image upload
* Batch prediction support
* Animated confidence bar
* Clean, minimal card layout
* Auto GPU/CPU detection

---

## 🚀 Future Improvements

🔹 Add Xception / EfficientNet support
🔹 Integrate video-level detection
🔹 Add Test-Time Augmentation (TTA) toggle
🔹 Export ONNX + TensorRT optimization
🔹 Add Dockerfile for deployment

---

## ❤️ Credits

Built by **Aditya Raj** 🎓
Guided and documented by **ChatGPT (GPT-5)** 🤖
*Focused on ethical, explainable AI for deepfake detection.*

<p align="center">
  <img src="https://forthebadge.com/images/badges/built-with-love.svg" alt="built with love badge"/>
  <img src="https://forthebadge.com/images/badges/powered-by-coffee.svg" alt="powered by coffee badge"/>
</p>
