# Automatic Detection of Lumpy Skin Disease (LSD) Using Deep Learning Techniques

![LSD Cover](assets/Lumpy-Skin-Disease.jpg)

An end-to-end deep learning system and interactive diagnostic web application for the automatic detection and classification of **Lumpy Skin Disease (LSD)** in cattle using transfer learning CNN architectures.

---

## 🌟 Key Features

1. **🔬 Interactive Diagnosis & Explainable AI (`app.py`):**
   - Real-time diagnostic evaluation of uploaded cow photos or preloaded clinical samples.
   - Outputs predicted class (`Positive for LSD` vs. `Normal / Healthy Skin`), confidence score, and interactive probability charts.
   - **🔥 Grad-CAM Visual Heatmaps (Explainable AI):** Generates gradient-weighted class activation maps to visually localize nodular lesions directly on the cow's dermis, eliminating black-box opacity.
   - **📑 Downloadable PDF Clinical Reports (`clinical_report.py`):** Generates certified 1-page A4 veterinary diagnostic certificates complete with cattle photograph, Grad-CAM attention heatmap, ear tag ID, confidence metrics, biosecurity action plan, and emergency helpline (`1962`).
   - Automated clinical veterinary recommendation guidelines based on diagnostic output.

2. **🤖 Dr. Bovine AI Veterinary Chatbot & Chart Bot:**
   - Trilingual interactive assistant (**English**, **ಕನ್ನಡ**, **हिन्दी**) for symptoms, transmission, care, and emergency helpline (`1962`).
   - In-chat interactive Plotly chart generation (Accuracy comparisons, loss curves, vector distributions, and efficiency frontiers).
   - 🩺 Interactive 5-question clinical symptom triage calculator.

3. **📊 Model Benchmarks & Comparison:**
   - Evaluates and benchmarks 6 leading CNN transfer learning architectures tested on bovine dermis datasets.
   - Interactive accuracy and loss comparison charts.

4. **💻 Command-Line Tool (`predict.py`):**
   - Fast, headless inference tool for automated pipelines or field batch processing.
   - `--gradcam` flag to generate and export Grad-CAM attention heatmap overlays.

5. **🧠 Training & Fine-Tuning Pipeline (`train_model.py`):**
   - MobileNetV2 transfer learning pipeline with heavy data augmentation fine-tuned on clinical LSD images and healthy bovine controls.

6. **🔐 Modern React Authentication App (`frontend/`):**
   - Responsive split-panel **Sign In** and **Sign Up** pages with Tailwind CSS, TypeScript, and shadcn folder conventions.
   - Authenticated clinical dashboard (`/dashboard`) embedding the diagnostic suite with floating AI Chatbot & Chart Bot.

7. **🚀 One-Click System Launcher (`run.sh`):**
   - Single shell script to launch both Vite React frontend (Port 5173) and Streamlit backend (Port 8501) and open the browser automatically.

---

## 📊 Model Benchmark Results

| Rank | Architecture | Test Accuracy | Test Loss | Parameters | Speed & Characteristics |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 🥇 | **MobileNetV2** | **94.16%** | **0.1671** | ~2.2M | Ultra-fast; inverted residuals, ideal for edge & mobile |
| 🥈 | **DenseNet-121** | **93.43%** | **0.1827** | ~7.0M | High feature reuse across dense connectivity blocks |
| 🥉 | **Xception** | **91.97%** | **0.2815** | ~20.8M | Depthwise separable convolutions |
| 4 | **VGG19** | **89.78%** | **0.3042** | ~143.6M | Deep classical convolutional layers |
| 5 | **InceptionV3** | **86.13%** | **0.3345** | ~21.8M | Multi-scale kernel filters |
| 6 | **ResNet50** | **60.58%** | **0.6777** | ~23.5M | Residual skip-connections |

---

## 🚀 Quick Start Guide

### 1. Clone the Repository
```bash
git clone https://github.com/kuvaleshcd-hue/-Automatic-Detection-of-Lumpy-Skin-Disease-LSD-.git
cd -Automatic-Detection-of-Lumpy-Skin-Disease-LSD-
```

### 2. Set Up Virtual Environment & Dependencies
```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 3. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 4. Run CLI Predictions with Grad-CAM & PDF Export
```bash
# Test on an infected cow image and generate Grad-CAM lesion heatmap
python predict.py assets/Lumpy-Skin-Disease.jpg --gradcam

# Generate official PDF clinical diagnostic certificate
python predict.py assets/Lumpy-Skin-Disease.jpg --pdf report.pdf --animal-id COW-9421

# Test on a healthy cattle control
python predict.py assets/Normal-Skin-Sample.jpg
```

### 5. Retrain the Neural Network (Optional)
```bash
python train_model.py
```

### 6. Launch the React Authentication Frontend (Optional)
```bash
cd frontend
npm install
npm run dev
```
Open your browser at `http://localhost:5173`.

---

## 📁 Repository Structure

```
├── app.py                      # Interactive Streamlit Web Application
├── predict.py                  # Standalone CLI prediction tool
├── train_model.py              # MobileNetV2 transfer learning training script
├── requirements.txt            # Python dependencies
├── components/ui/              # shadcn UI components (sign-in-page)
├── frontend/                   # React + TypeScript + Tailwind Vite frontend
│   ├── src/components/ui/      # Sign-in and sign-up page components
│   ├── src/demo.tsx            # Auth routes & demo container
│   ├── package.json
│   ├── tailwind.config.js
│   └── vite.config.ts
├── assets/                     # Diagnostic reference samples and visual assets
│   ├── Lumpy-Skin-Disease.jpg  # Confirmed clinical LSD reference
│   └── Normal-Skin-Sample.jpg  # Confirmed healthy control
├── models_weights/             # Pretrained base weights & trained fine-tuned model
│   └── trained_lsd_mobilenetv2.keras # Fine-tuned MobileNetV2 classifier
├── training_data/              # Clinical dataset (LSD lesions & normal controls)
├── Notebooks/                  # Research exploratory Jupyter notebooks
└── Reference Papers/           # Reference academic papers & clinical documentation
```

---

## 📚 Dataset & Clinical References

1. **Center for Food Security and Public Health (CFSPH):** Iowa State University Clinical Image Archive — [CFSPH Disease Info](https://www.cfsph.iastate.edu/diseaseinfo/disease-images/?disease=lumpy-skin-disease&lang=en)
2. **Kumar, Sachin; Shastri, Sourabh (2022):** *Lumpy Skin Images Dataset*, Mendeley Data, V1, doi: 10.17632/w36hpf86j2.1
3. **Afshari Safavi, E. (2022):** *Assessing machine learning techniques in forecasting lumpy skin disease occurrence based on meteorological and geospatial features*, Trop Anim Health Prod 54, 55. https://doi.org/10.1007/s11250-022-03073-2
4. **Shah, Arya et al. (2022):** *Automatic Detection Of Lumpy Skin Disease Using Deep Learning Techniques*.

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
