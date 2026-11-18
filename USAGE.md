# Automatic Detection of Lumpy Skin Disease (LSD) - User Guide

This repository contains deep learning research and tools for detecting and classifying **Lumpy Skin Disease (LSD)** in cattle.

---

## 🚀 1. Interactive Streamlit Web Application

The Streamlit web application is running live at:
👉 **[http://localhost:8501](http://localhost:8501)**

### Included Features:
- **🔬 Interactive Diagnosis:** Test preloaded clinical samples (Infected LSD vs. Healthy Control) or upload your own cow photos with instant confidence distributions and veterinary protocols.
- **💬 Text Assistant (Q&A):** Interactive chat assistant with quick topic buttons for clinical questions, vector transmission, supportive care, and deep learning architectures.
- **📊 Model Benchmarks & Comparison:** Interactive charts comparing all 6 CNN architectures (MobileNetV2, DenseNet-121, Xception, VGG19, InceptionV3, ResNet50).
- **📚 Research Papers & Clinical Context:** Key takeaways and figure archives from the 6 referenced bovine dermatology studies.

### To Start or Restart Streamlit:
```bash
STREAMLIT_CONFIG_DIR="$PWD/.streamlit" STREAMLIT_BROWSER_GATHER_USAGE_STATS=false .venv/bin/streamlit run app.py --server.port 8501
```

---

## 💻 2. Command-Line Predictor (CLI)

You can run automated diagnosis directly from your terminal:

```bash
# Basic prediction on an image
.venv/bin/python predict.py assets/Lumpy-Skin-Disease.jpg

# Test on normal / healthy cattle control
.venv/bin/python predict.py assets/Normal-Skin-Sample.jpg

# Select a specific CNN architecture (e.g., DenseNet-121, MobileNetV2, etc.)
.venv/bin/python predict.py assets/Lumpy-Skin-Disease.jpg --model densenet121
```

---

## 📊 3. Research Benchmark Summary

| Rank | Architecture | Test Accuracy | Test Loss | Characteristics |
| :---: | :--- | :---: | :---: | :--- |
| 🥇 | **MobileNetV2** | **94.16%** | **0.1671** | Lightweight (~2.2M params), inverted residuals, optimal for mobile/edge |
| 🥈 | **DenseNet-121** | **93.43%** | **0.1827** | Feature reuse across dense connectivity blocks |
| 🥉 | **Xception** | **91.97%** | **0.2815** | Depthwise separable convolutions |
| 4 | **VGG19** | **89.78%** | **0.3042** | Classic deep convolutional architecture |
| 5 | **InceptionV3** | **86.13%** | **0.3345** | Multi-scale kernel filters |
| 6 | **ResNet50** | **60.58%** | **0.6777** | Suboptimal convergence on standard fine-tuning schedule |
