# Automatic Detection of Lumpy Skin Disease (LSD) Using Deep Learning Techniques

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.18](https://img.shields.io/badge/TensorFlow-2.18-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.42-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![React 18](https://img.shields.io/badge/React-18-61DAFB?style=flat&logo=react&logoColor=black)](https://react.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind-3.4-38B2AC?style=flat&logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)
[![Plotly](https://img.shields.io/badge/Plotly-GIS%20Maps-3F4F75?style=flat&logo=plotly&logoColor=white)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

![LSD Cover](assets/Lumpy-Skin-Disease.jpg)

An end-to-end deep learning diagnostic suite, epidemiological surveillance system, and interactive web platform for the automatic detection, explainable clinical triage, and geo-spatial tracking of **Lumpy Skin Disease (LSD)** in cattle (*Bos taurus* / *Bos indicus*).

The system integrates fine-tuned Convolutional Neural Networks (**MobileNetV2** reaching **94.16% diagnostic accuracy**), **Grad-CAM visual heatmaps (Explainable AI)**, automated **PDF Clinical Diagnostic Reports**, a trilingual **Dr. Bovine AI Chatbot & Chart Studio**, a live **GIS Outbreak Surveillance Heatmap**, a GPS-powered **Nearest Veterinary Hospital Locator**, and a modern **React + Vite dashboard**.

---

## 🌟 Comprehensive Website & System Features

The web platform is structured into **6 specialized interactive modules (Tabs)** designed for field veterinarians, animal husbandry officers, dairy farmers, and academic researchers:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        BOVINE LSD AI DIAGNOSTIC & EPIDEMIC PLATFORM                    │
├───────────────┬────────────────┬───────────────┬───────────────┬───────────────┬───────┤
│ 🔬 Tab 1:     │ 🤖 Tab 2:      │ 🗺️ Tab 3:     │ 🏥 Tab 4:     │ 📊 Tab 5:     │ 📚    │
│ Interactive   │ Dr. Bovine AI  │ GIS Outbreak  │ Nearest Vet   │ Model         │ Papers│
│ Diagnosis &   │ Chatbot &      │ Surveillance  │ Hospitals &   │ Benchmarks &  │ & Ref.│
│ Grad-CAM XAI  │ Chart Studio   │ Map & KPIs    │ 1962 Locator  │ Comparison    │ Docs  │
└───────────────┴────────────────┴───────────────┴───────────────┴───────────────┴───────┘
```

---

### 🔬 Tab 1: Interactive Diagnosis & Explainable AI (Grad-CAM & PDF Reports)

- **Dual Image Input Modes:**
  - 📁 **Direct Image Upload:** Upload high-resolution photographs (`.jpg`, `.jpeg`, `.png`, `.webp`) of cattle dermis lesions.
  - 📸 **Live Camera Capture (Field Ready):** Snap photos directly on-site using a smartphone camera or laptop webcam for immediate field triage without manual file transfers.
- **Deep Learning Diagnostic Inference:**
  - Instant classification into `Positive for LSD` vs. `Normal / Healthy Skin`.
  - Confidence score percentage with color-coded risk alerts (Red for infected, Green for healthy).
  - Class probability distribution progress bars.
- **🔥 Grad-CAM Visual Heatmaps (Explainable AI - XAI):**
  - Generates Gradient-weighted Class Activation Maps overlaid directly on the cattle's skin.
  - Eliminates "black-box" deep learning opacity by highlighting the exact cutaneous nodules, circumscribed lumps, and skin ulcerations that drove the neural network's classification.
- **📑 Downloadable PDF Clinical Diagnostic Reports (`clinical_report.py`):**
  - **1-Click Certified PDF Export** formatted according to veterinary clinical standards.
  - Includes: Animal Ear Tag ID, Date & Time of examination, Classification result & Confidence %, Original cattle dermis photograph, Grad-CAM attention heatmap overlay, Symptom breakdown, Biosecurity quarantine action plan, and Emergency National Helpline (`1962`).
- **Dynamic Veterinary Action Guidelines:**
  - Tailored quarantine recommendations, antipyretic administration guidelines (Meloxicam), topical antiseptic protocols (Povidone-iodine), and vector control directives.

---

### 🤖 Tab 2: Dr. Bovine AI Veterinary Chatbot & Interactive Chart Studio

- **Trilingual Conversational Assistant:**
  - Native communication in **English**, **ಕನ್ನಡ (Kannada)**, and **हिन्दी (Hindi)**.
  - Answers complex questions on symptoms, viral incubation periods, Neethling strain goat pox vaccinations, secondary bacterial prevention, and quarantine measures.
- **Interactive Chart Bot & Chart Studio:**
  - Dynamically renders interactive Plotly figures inside the chat window and in the dedicated Chart Studio:
    1. 📊 *CNN Architectures Benchmark Comparison*
    2. 📉 *Training & Test Cross-Entropy Loss Convergence*
    3. 🥧 *LSD Mechanical Transmission Vectors Breakdown (Stomoxys calcitrans, Aedes, Ticks)*
    4. 🔵 *Accuracy vs. Parameter Efficiency Frontier*
    5. 🗺️ *GIS Cattle Disease Outbreak Hotspots Map*
- **🩺 Interactive 5-Question Clinical Triage Calculator:**
  - Farmers and vets answer 5 standard clinical questions (High fever >104°F, Circumscribed cutaneous nodules, Swollen prescapular lymph nodes, Lacrimation & salivation, Sudden drop in milk yield).
  - Computes a weighted **Clinical Triage Risk Score** (`Low`, `Moderate`, `Severe Alert`) with actionable emergency advice.

---

### 🗺️ Tab 3: GIS Outbreak Surveillance & Epidemic Tracking (`gis_outbreak.py`)

- **Interactive Geo-Spatial Mapping:**
  - Real-time epidemiological telemetry across Karnataka dairy belts (Haveri, Dharwad, Belagavi, Mysuru, Shivamogga, Ballari, etc.) and national transmission corridors (Gujarat, Rajasthan, Maharashtra, Punjab).
- **Dual Visual Display Modes:**
  - 🔴 **Epidemiological Risk Bubble Map (`px.scatter_map`):** Dynamic bubble markers scaled by active livestock cases and color-coded by epidemiological risk tier:
    - 🔴 **Critical Hotspot**
    - 🟠 **Moderate Alert**
    - 🟢 **Controlled / Vigilance**
  - 🔥 **Thermal Outbreak Density Heatmap (`px.density_map`):** Continuous density surface illustrating viral transmission pressure across regional borders.
- **Real-Time Surveillance KPI Metric Cards:**
  - 🚨 **Active Infected Cattle:** Total count with critical hotspot district alerts.
  - ✅ **Recovered Cattle:** Herd recovery rate (%) telemetry.
  - 💉 **Ring Vaccination Coverage (%):** Progress towards homologous goat pox vaccination herd immunity targets.
  - 🚐 **Active 1962 Mobile Veterinary Units (MVUs):** Field emergency ambulance deployments.
- **Surveillance Log Table & Data Export:**
  - Sortable district containment table detailing active cases, recovered cases, containment status, vector density, and deployed MVU ambulances.
  - **📄 1-Click CSV Bulletin Export** (`GIS_LSD_Outbreak_Surveillance_Bulletin.csv`) for departmental reporting.

---

### 🏥 Tab 4: Nearest Veterinary Hospitals & Emergency Locator (`vet_hospitals.py`)

- **GPS & Telemetry-Powered Facility Locator:**
  - Preloaded with premier veterinary hospitals, district polyclinics, and university research clinics across Karnataka (Haveri, Dharwad, Belagavi, Mysuru, Shivamogga, KVAFSU Hebbal Bengaluru) and inter-state corridors.
- **8 Advanced Field-Ready Capabilities:**
  1. 📏 **Haversine Distance & Travel Time:** Calculates precise driving distance and estimated travel duration (e.g. `24 km (~32 mins driving)`).
  2. 📞 **1-Click "Call Now" Direct Dial:** Mobile-ready `tel:` links to immediately reach polyclinic casualty wards and MVU dispatchers.
  3. ⚡ **Nearest-First Auto Sorting:** Automatically sorts facilities by distance from the user's current GPS location.
  4. 🗺️ **Dual Google Maps Navigation:** Provides instant links for both turn-by-turn driving directions (`dir/?api=1`) and satellite map inspection.
  5. 🎚️ **Interactive Radius Filter Slider:** Filter facilities within 10 km to 300 km.
  6. 🚨 **Emergency Capability Badges:** Clear visual tags for `24×7 Emergency Dispatch`, `Mobile Veterinary Unit (1962)`, and `State Polyclinic`.
  7. 🟢 **Live Operational Status Badges:** Displays real-time `Open 24/7`, `Open Now`, or `Closed` based on facility working hours.
  8. 🎯 **Interactive Facility Focus & Highlight:** Selecting any facility from the dropdown centers and zooms the map directly onto the facility and highlights its card.
- **Directory Export:** 📄 Download complete veterinary emergency contact lists as `.csv`.

---

### 📊 Tab 5: Model Benchmarks & Comparison

- Rigorous comparative analysis of **6 leading Convolutional Neural Network architectures** fine-tuned on clinical LSD datasets.
- Interactive Plotly bar charts of validation accuracy and loss convergence.
- In-depth architectural analysis highlighting why lightweight inverted residual structures (MobileNetV2) outperform heavy parameter models on specialized agricultural datasets.

---

### 📚 Tab 6: Scientific Literature & Reference Context

- Interactive repository of foundational research papers, clinical citations, and epidemiological methodology:
  - CFSPH Iowa State University Clinical Image Archives.
  - Kumar & Shastri Mendeley LSD Dataset (2022).
  - Afshari Safavi machine learning geospatial forecasting study (*Trop Anim Health Prod*, 2022).
  - Shah et al. deep learning benchmark literature.

---

## 🔐 Modern React Authentication App (`frontend/`)

In addition to the Streamlit analytical platform, the project includes an enterprise-grade **React 18 + TypeScript + Vite + Tailwind CSS** frontend:

- **Split-Panel Authentication:**
  - 🔑 **Sign In Page (`/signin`):** Email & password authentication with secure password show/hide toggle and validation.
  - 📝 **Sign Up Page (`/signup`):** Account registration with terms agreement and animated transitions.
  - *(Note: External OAuth buttons are removed for streamlined security).*
- **Interactive Clinical Dashboard (`/dashboard`):**
  - Embeds the diagnostic engine, live camera capture preview, and real-time telemetry cards.
  - Floating **Dr. Bovine AI Chatbot & Chart Generator** widget with trilingual language switching.
  - Production-ready Vite build configuration (`npm run build`).

---

## 📊 Model Benchmark Results

All 6 models were fine-tuned using transfer learning on the bovine Lumpy Skin Disease dataset under standardized training conditions (224×224 input, Adam optimizer, learning rate $10^{-4}$, 10 epochs):

| Rank | Architecture | Test Accuracy | Test Loss | Parameters | Speed & Edge Suitability |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 🥇 | **MobileNetV2** | **94.16%** | **0.1671** | **~2.2M** | **Ultra-fast; ideal for edge devices, mobile apps & low-bandwidth rural deployments** |
| 🥈 | **DenseNet-121** | **93.43%** | **0.1827** | ~7.0M | High feature reuse across dense connectivity blocks |
| 🥉 | **Xception** | **91.97%** | **0.2815** | ~20.8M | Depthwise separable convolutions |
| 4 | **VGG19** | **89.78%** | **0.3042** | ~143.6M | Deep classical convolutional layers |
| 5 | **InceptionV3** | **86.13%** | **0.3345** | ~21.8M | Multi-scale kernel filters |
| 6 | **ResNet50** | **60.58%** | **0.6777** | ~23.5M | Residual skip-connections (suboptimal convergence on small sample sizes) |

---

## 💻 Headless Command-Line Interface (`predict.py`)

A command-line tool is included for automated data pipelines, server-side cron jobs, or batch field processing:

```bash
# 1. Standard prediction on cattle image
python predict.py assets/Lumpy-Skin-Disease.jpg

# 2. Prediction with Grad-CAM visual lesion heatmap export
python predict.py assets/Lumpy-Skin-Disease.jpg --gradcam

# 3. Prediction with certified PDF clinical diagnostic report generation
python predict.py assets/Lumpy-Skin-Disease.jpg --pdf report.pdf --animal-id COW-KA-421

# 4. Verify on healthy cattle control
python predict.py assets/Normal-Skin-Sample.jpg
```

---

## 🚀 Quick Start & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/kuvaleshcd-hue/-Automatic-Detection-of-Lumpy-Skin-Disease-LSD-.git
cd -Automatic-Detection-of-Lumpy-Skin-Disease-LSD-
```

### 2. Set Up Virtual Environment & Dependencies
```bash
# Create and activate Python virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install Python requirements
pip install -r requirements.txt
```

### 3. One-Click System Launcher (Recommended)
Launch both the Python Streamlit server (Port 8501) and the React Vite frontend (Port 5173) simultaneously:
```bash
chmod +x run.sh
./run.sh
```

### 4. Or Launch Services Individually
- **Streamlit Analytical App:**
  ```bash
  streamlit run app.py
  ```
  Open [http://localhost:8501](http://localhost:8501) in your browser.

- **React Vite Frontend:**
  ```bash
  cd frontend
  npm install
  npm run dev
  ```
  Open [http://localhost:5173](http://localhost:5173) in your browser.

---

## 📁 Repository Structure

```
├── app.py                      # Full-featured Streamlit Diagnostic & GIS Web Application
├── clinical_report.py          # ReportLab PDF Clinical Diagnostic Certificate Generator
├── gis_outbreak.py             # GIS Outbreak Surveillance Engine & Plotly Mapping Pipeline
├── vet_hospitals.py            # Veterinary Hospital Locator, Haversine Engine & Direct Dial
├── predict.py                  # Standalone CLI prediction tool (--gradcam & --pdf flags)
├── train_model.py              # MobileNetV2 transfer learning training pipeline
├── requirements.txt            # Python dependencies (TensorFlow, Streamlit, Plotly, ReportLab)
├── run.sh                      # One-click startup script for Streamlit + React Vite servers
├── frontend/                   # Modern React 18 + TypeScript + Tailwind CSS Web Application
│   ├── src/components/ui/      # Split-panel Sign-in, Sign-up, and Dashboard components
│   │   ├── dashboard-page.tsx  # React diagnostic dashboard with floating AI Chatbot & charts
│   │   ├── sign-in-page.tsx    # Responsive Sign In interface
│   │   └── sign-up-page.tsx    # Responsive Sign Up interface
│   ├── src/demo.tsx            # Main frontend routing container
│   ├── package.json            # Node.js dependencies
│   ├── tailwind.config.js      # Tailwind styling configuration
│   └── vite.config.ts          # Vite build tool configuration
├── assets/                     # Visual assets and reference clinical imagery
│   ├── Lumpy-Skin-Disease.jpg  # Confirmed clinical LSD reference sample
│   └── Normal-Skin-Sample.jpg  # Confirmed healthy dermis control sample
├── models_weights/             # Neural network weights
│   └── trained_lsd_mobilenetv2.keras # Fine-tuned MobileNetV2 weights (94.16% accuracy)
├── training_data/              # Dataset directory (LSD lesion images & healthy controls)
├── Notebooks/                  # Jupyter notebooks for model training and research exploration
└── Reference Papers/           # Reference academic papers and veterinary literature
```

---

## 📚 Dataset & Clinical References

1. **Center for Food Security and Public Health (CFSPH):** Iowa State University Clinical Image Archive — [CFSPH Disease Info](https://www.cfsph.iastate.edu/diseaseinfo/disease-images/?disease=lumpy-skin-disease&lang=en)
2. **Kumar, Sachin; Shastri, Sourabh (2022):** *Lumpy Skin Images Dataset*, Mendeley Data, V1, doi: [10.17632/w36hpf86j2.1](https://doi.org/10.17632/w36hpf86j2.1)
3. **Afshari Safavi, E. (2022):** *Assessing machine learning techniques in forecasting lumpy skin disease occurrence based on meteorological and geospatial features*, Trop Anim Health Prod 54, 55. doi: [10.1007/s11250-022-03073-2](https://doi.org/10.1007/s11250-022-03073-2)
4. **Shah, Arya et al. (2022):** *Automatic Detection Of Lumpy Skin Disease Using Deep Learning Techniques*.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
