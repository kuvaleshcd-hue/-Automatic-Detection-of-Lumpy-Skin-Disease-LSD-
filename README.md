# Automatic Detection of Lumpy Skin Disease (LSD) Using Deep Learning Techniques

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.18](https://img.shields.io/badge/TensorFlow-2.18-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![TensorFlow Lite](https://img.shields.io/badge/TensorFlow%20Lite-2.7MB%20Edge%20INT8-FFA800?style=flat&logo=tensorflow&logoColor=white)](https://tensorflow.org/lite)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-Universal%20Edge-005CED?style=flat&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.42-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![React 18](https://img.shields.io/badge/React-18-61DAFB?style=flat&logo=react&logoColor=black)](https://react.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind-3.4-38B2AC?style=flat&logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)
[![Plotly](https://img.shields.io/badge/Plotly-GIS%20Maps-3F4F75?style=flat&logo=plotly&logoColor=white)](https://plotly.com/)
[![ReportLab](https://img.shields.io/badge/ReportLab-PDF%20Certificates-D13838?style=flat&logo=adobeacrobatreader&logoColor=white)](https://www.reportlab.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

![LSD Cover](assets/Lumpy-Skin-Disease.jpg)

An end-to-end deep learning diagnostic suite, epidemiological surveillance system, and interactive web platform for the automatic detection, explainable clinical triage, and geo-spatial tracking of **Lumpy Skin Disease (LSD)** in cattle (*Bos taurus* / *Bos indicus*).

The platform integrates fine-tuned Convolutional Neural Networks (**MobileNetV2** reaching **94.16% diagnostic accuracy**), **Offline Edge AI Model Compression (TensorFlow Lite INT8 Quantization down to 2.73 MB & ONNX Runtime)**, **Grad-CAM visual heatmaps (Explainable AI)**, automated **PDF Clinical Diagnostic Reports**, a trilingual **Dr. Bovine AI Chatbot & Chart Studio**, a live **GIS Outbreak Surveillance Heatmap**, a GPS-powered **Nearest Veterinary Hospital Locator**, and a modern **React 18 + Vite dashboard**.

---

## 🏗️ End-to-End System Architecture

```
                                  [ Cattle Dermis Image Input ]
                                  /                           \
                   📁 Direct Photo Upload           📸 Live Field Camera Capture
                                  \                           /
                                 ▼                             ▼
                ┌─────────────────────────────────────────────────────────────┐
                │          HIGH-SPEED INFERENCE & EDGE COMPRESSION             │
                │                                                             │
                │   ⚡ TFLite INT8 Quantized (2.73 MB, 5.5 ms) - 100% OFFLINE │
                │   📱 TFLite Float32 (9.73 MB, 9.3 ms)                      │
                │   🌐 ONNX Runtime (9.76 MB, 4.9 ms) - Cross-Platform Edge   │
                │   🧠 TensorFlow / Keras Baseline (22.0 MB, 32.0 ms)         │
                └──────────────────────────────┬──────────────────────────────┘
                                               │
                                               ▼
         ┌─────────────────────────────────────────────────────────────────────────────┐
         │                    CLINICAL DECISION SUPPORT & EXPLAINABILITY               │
         ├─────────────────────────────┬───────────────────────────────┬───────────────┤
         │ 🔥 Grad-CAM Heatmaps (XAI)  │ 📑 Certified PDF Diagnostic   │ 🏥 Nearest Vet│
         │ Localizes nodular lesions   │ Reports with Animal Ear Tag   │ Hospitals with│
         │ directly on cow dermis      │ ID, biosecurity & 1962 hotline│ GPS directions│
         └─────────────────────────────┴───────────────────────────────┴───────────────┘
                                               │
                                               ▼
         ┌─────────────────────────────────────────────────────────────────────────────┐
         │                   EPIDEMIOLOGICAL SURVEILLANCE & TRIAGE                     │
         ├─────────────────────────────────────────────┬───────────────────────────────┤
         │ 🗺️ GIS Outbreak Bubble & Heatmaps            │ 🤖 Trilingual Dr. Bovine AI   │
         │ Regional cluster telemetry, vaccination &   │ Chatbot & Interactive Chart   │
         │ 1962 Mobile Veterinary Unit (MVU) tracking  │ Studio (English, ಕನ್ನಡ, हिन्दी)│
         └─────────────────────────────────────────────┴───────────────────────────────┘
```

---

## 🌟 Comprehensive Website & System Features

The web platform is structured into **6 specialized interactive modules (Tabs)** designed for field veterinarians, animal husbandry officers, dairy farmers, and academic researchers:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        BOVINE LSD AI DIAGNOSTIC & EPIDEMIC PLATFORM                    │
├───────────────┬────────────────┬───────────────┬───────────────┬───────────────┬───────┤
│ 🔬 Tab 1:     │ 🤖 Tab 2:      │ 🗺️ Tab 3:     │ 🏥 Tab 4:     │ 📊 Tab 5:     │ 📚    │
│ Interactive   │ Dr. Bovine AI  │ GIS Outbreak  │ Nearest Vet   │ Model         │ Papers│
│ Diagnosis,    │ Chatbot &      │ Surveillance  │ Hospitals &   │ Benchmarks &  │ & Ref.│
│ Offline Edge  │ Chart Studio   │ Map & KPIs    │ 1962 Locator  │ Compression   │ Docs  │
│ & Grad-CAM    │                │               │               │               │       │
└───────────────┴────────────────┴───────────────┴───────────────┴───────────────┴───────┘
```

---

### 🔬 Tab 1: Interactive Diagnosis, Explainable AI & Offline Field Engine

- **Dual Image Input Modes:**
  - 📁 **Direct Image Upload:** Upload high-resolution photographs (`.jpg`, `.jpeg`, `.png`, `.webp`) of cattle dermis lesions.
  - 📸 **Live Camera Capture (Field Ready):** Snap photos directly on-site using a smartphone camera or laptop webcam for immediate field triage without manual file transfers.
- **⚡ Diagnostic Inference Engine & Offline Rural Mode (`offline_inference.py`):**
  - Select between 4 execution engines directly in the UI:
    1. ⚡ **TensorFlow Lite (INT8 Dynamic Quantization - 2.73 MB, 5.5 ms):** Top recommendation for low-cost Android smartphones in remote rural villages with zero internet.
    2. 📱 **TensorFlow Lite (Float32 - 9.73 MB, 9.3 ms):** High-precision mobile inference.
    3. 🌐 **ONNX Runtime (9.76 MB, 4.9 ms):** Universal cross-platform engine (iOS, Windows, WebAssembly, ARM Linux).
    4. 🧠 **TensorFlow / Keras (22.0 MB, 32.0 ms):** Baseline server-grade model.
  - **📶 100% Offline Status Badge:** Live indicator displaying zero-cloud dependency, active model size, and edge CPU latency in milliseconds.
- **🔥 Grad-CAM Visual Heatmaps (Explainable AI - XAI):**
  - Generates Gradient-weighted Class Activation Maps overlaid directly on the cattle's skin.
  - Eliminates "black-box" deep learning opacity by highlighting the exact cutaneous nodules, circumscribed lumps, and skin ulcerations that drove the neural network's classification.
- **🩺 Clinical Severity Grading & Lesion Burden Telemetry (`severity_grading.py`):**
  - Quantifies cutaneous lesion burden directly from Grad-CAM activation heatmaps:
    - **Active Lesion Dermis Surface Area Coverage (%):** Dermic pixels with activation $\ge 0.38$.
    - **Severe Necrotic Core Density (%):** Peak ulceration cores with activation $\ge 0.72$.
    - **Composite Clinical Severity Index (0–100 Scale):** Weighted formula:
      $$\text{Severity Index} = 0.48 \times \min(100, \text{Coverage} \times 2.85) + 0.32 \times \min(100, \text{Necrotic} \times 4.60) + 0.20 \times \text{Confidence}$$
  - **FAO / WOAH Clinical Staging Matrix:**
    | Clinical Stage | Severity Index | Dermis Burden | Quarantine | Clinical Prognosis | Recommended Veterinary Intervention |
    | :--- | :---: | :---: | :---: | :---: | :--- |
    | **Grade 0: Normal / Negative** | 0 / 100 | 0.0% | 0 Days | Healthy (100%) | Routine herd inspection, annual homologous vaccination |
    | **Grade 1: Mild (Stage 1)** | 10 – 38 | < 12.0% | 21 Days | Favorable (85–95%) | Pen isolation, topical Povidone-iodine 5%, oral NSAID (Meloxicam) |
    | **Grade 2: Moderate (Stage 2)** | 39 – 68 | 12.0 – 28.0% | 28 Days | Guarded (65–80%) | Herd cordon, Long-Acting Oxytetracycline 20 mg/kg, Flunixin, ring vaccination |
    | **Grade 3: Severe (Stage 3)** | 69 – 100 | > 28.0% | 42 Days | Critical (< 50%) | Emergency 1962 MVU dispatch, IV fluid resuscitation, debridement of sitfasts |
  - Visualized via an interactive **Plotly Severity Gauge meter**, 4 KPI telemetry cards, stage-specific treatment protocol box, and integrated into certified PDF clinical reports.
- **🔬 Differential Diagnosis & Clinical Mimic Rule-Out (`differential_diagnosis.py`):**
  - Clinical discrimination distinguishing genuine Lumpy Skin Disease (Capripoxvirus) from look-alike bovine dermatological pathologies:
    1. **Pseudo-LSD / Bovine Herpes Mammillitis (BoHV-2):** Superficial circular/horseshoe plaques confined to teats/udder without deep necrotic sitfasts.
    2. **Bovine Dermatophilosis (Senkobo Disease / *D. congolensis*):** Matted "paint-brush" hair crusts; plucking scabs reveals bleeding surface.
    3. **Ringworm (*Trichophyton verrucosum*):** Circular asbestos-like grayish scales, alopecia, afebrile.
    4. **Bovine Papillomatosis (Warts):** Dry exophytic cauliflower-like horny growths without fever.
    5. **Insect Bite Hypersensitivity (Urticaria):** Transient itchy plaques pitting on digital pressure (< 24 hrs).
  - **FAO / WOAH Bovine Dermatological Differential Matrix:**
    | Pathological Condition | Etiology | Lesion Morphology | Predilection Site | Fever / Pyrexia | Lymph Nodes | Confirmatory Assay |
    | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
    | **Lumpy Skin Disease (LSD)** | *Capripoxvirus* | Firm intradermal nodules; necrotic 'sitfasts' | Generalized, whole body | **High (>40°C)** | **Marked (4-10x)** | Real-Time PCR (*RPO30/P32*) |
    | **Pseudo-LSD (Mammillitis)** | *Bovine Herpesvirus 2* | Superficial ring/horseshoe plaques; non-necrotic | Teats, udder, perineum | Absent / Mild | Normal | BoHV-2 PCR / Serology |
    | **Bovine Dermatophilosis** | *D. congolensis* | Matted paint-brush crusts leaving raw bleeding dermis | Dorsal midline, withers | Normal / Mild | Normal | Giemsa stain ('railroad tracks') |
    | **Ringworm (Dermatophytosis)** | *T. verrucosum* | Asbestos-like grayish circular crusts; alopecia | Periocular, ears, neck | **Absent (0%)** | Normal | 10% KOH mount / Wood's lamp |
    | **Bovine Papillomatosis** | *Papillomavirus (BPV)* | Cauliflower-like verrucous horny growths | Head, neck, teats | **Absent (0%)** | Normal | Histopathology / BPV PCR |
    | **Insect Bite Urticaria** | Allergic / Culicoides | Flat edematous wheals pitting on pressure | Shoulders, flanks, muzzle | **Absent (0%)** | Normal | Rapid response to Antihistamines |
  - Interactive **Diagnostic Wizard**: Refine Bayesian suspicion scores with on-field physical signs.
  - Interactive **Plotly Differential Radar** & **Suspicion Percentage Bar Charts**.
  - Documented in the **Certified PDF Clinical Diagnostic Report**.
- **🐄 Herd Transmission Risk & Biosecurity Action Planner (`herd_risk_planner.py`):**
  - Evaluates local herd contagion threat ($R_0$ transmission model) based on index case severity, herd size, vaccination shield coverage, mechanical vector pressure, and outbreak proximity.
  - **Epidemiological Risk Index (0–100 Scale):**
    - `0–24: Low Risk` (1.0 km surveillance buffer; 14-day observation).
    - `25–49: Moderate Risk` (3.0 km precautionary buffer; 21-day quarantine).
    - `50–74: High Risk` (5.0 km containment cordon; 28-day ring quarantine).
    - `75–100: Critical / Outbreak Alert` (10.0 km statutory ring vaccination & quarantine; 42 days).
  - **30-Day Epidemiological Projection Curve:** Plotly sigmoidal trajectory contrasting *Unmitigated Outbreak* against *Mitigated Action Plan*, calculating total cattle protected, lost milk volume (Liters), and economic loss prevented (₹).
  - **4-Phase Time-Bound Biosecurity Roadmap:**
    - **Phase 1 (Hours 0–24):** Emergency physical isolation 25m downwind, deltamethrin 1% vector barrier, 1962 hotline notification, transit freeze.
    - **Phase 2 (Days 1–7):** Ring-vaccination blitz within 3–5 km radius, NSAID antipyretic therapy, topical larvicidal dressings.
    - **Phase 3 (Days 8–28):** Twice-daily temperature triage (>39.5°C viremia), strict milk pasteurization/withholding, 2% hypochlorite disinfection.
    - **Phase 4 (Days 29–60):** Necrotic scab sloughing verification, terminal caustic soda barn wash, livestock insurance claim filing.
  - Interactive checklist embedded directly in the UI and summarized in certified PDF clinical reports.
- **📑 Downloadable PDF Clinical Diagnostic Reports (`clinical_report.py`):**
  - **1-Click Certified PDF Export** formatted according to veterinary clinical standards.
  - Includes: Animal Ear Tag ID, Date & Time of examination, Classification result & Confidence %, Original cattle dermis photograph, Grad-CAM attention heatmap overlay, Clinical Severity Staging box (Grade, Score, Lesion Burden, Quarantine, Prognosis), Differential Diagnosis rule-out call, Herd Transmission Risk strip, 4-Phase Biosecurity action plan, and Emergency National Helpline (`1962`).
- **📱 1-Click Offline Edge Model Export:**
  - Direct in-browser download buttons for `lsd_mobilenetv2_quantized.tflite` (2.73 MB) and `lsd_mobilenetv2.onnx` (9.76 MB) for instant deployment onto field tablets and edge stations.

---

### 🤖 Tab 2: Dr. Bovine AI Veterinary Chatbot & Interactive Chart Studio

- **Trilingual Conversational Assistant:**
  - Native communication in **English**, **ಕನ್ನಡ (Kannada)**, and **हिन्दी (Hindi)**.
  - Answers complex questions on symptoms, viral incubation periods, Neethling strain goat pox vaccinations, secondary bacterial prevention, quarantine measures, and **offline mobile edge deployment**.
- **⚡ Split-Screen Layout (AI Chatbot on Left + Compact Chart Box on Right):**
  - **Left Section (60%):** Houses the conversational veterinary assistant, quick knowledge pills (`Symptoms`, `Transmission`, `Treatment`, `AI Models`, `1962 Helpline`), bounded scrollable message container (460px height), and chat input.
  - **Right Section (40%):** Features a dedicated **Interactive Chart Box** that displays live Plotly figures synchronized with the chat conversation, including a 9-chart dropdown selector, instant switch pills, and edge benchmark telemetry.
- **Interactive Chart Box & Chart Studio:**
  - Dynamically renders interactive Plotly figures in the right-side Chart Box or full-width Studio:
    1. 📊 *CNN Architectures Benchmark Comparison*
    2. 📉 *Training & Test Cross-Entropy Loss Convergence*
    3. 🥧 *LSD Mechanical Transmission Vectors Breakdown (Stomoxys calcitrans, Aedes, Ticks)*
    4. 🔵 *Accuracy vs. Parameter Efficiency Frontier*
    5. 🗺️ *GIS Cattle Disease Outbreak Hotspots Map*
    6. ⚡ *Mobile Edge Model Compression & Latency Frontier (Offline TFLite / ONNX)*
    7. 🩺 *FAO / WOAH Clinical Severity & Quarantine Matrix (Stage 1 to 3)*
    8. 🔬 *FAO / WOAH Bovine Dermatological Differential Biomarker Radar*
    9. 🐄 *FAO / WOAH 30-Day Herd Outbreak Projection Curve (Mitigated vs Unmitigated)*
- **🩺 Interactive 5-Question Clinical Triage Calculator:**
  - Farmers and vets answer 5 standard clinical questions (High fever >104°F, Circumscribed cutaneous nodules, Swollen prescapular lymph nodes, Lacrimation & salivation, Sudden drop in milk yield).
  - Computes a weighted **Clinical Triage Risk Score** (`Low`, `Moderate`, `Severe Alert`) with actionable emergency advice.
- **💬 Standalone Offline LSD Information Assistant (`chatbot.py`):**
  - **Module 2: 100% Offline Retrieval Assistant:** Powered by a deterministic offline veterinary knowledge base requiring zero OpenAI/cloud API keys.
  - Answers core questions on:
    - **What is LSD:** Etiology, Capripoxvirus taxonomy, systemic impacts.
    - **Clinical Symptoms:** Pyrexia (>40°C), firm cutaneous nodules (2-5cm), lymphadenopathy, milk drop.
    - **Transmission & Vectors:** Stable flies (*Stomoxys*), mosquitoes (*Aedes*), ticks, shared needles.
    - **Prevention & Biosecurity:** Quarantine cordons, pyrethroid vector sprays, shed hygiene.
    - **Vaccination Protocols:** Homologous *Lumpi-ProVacInd* / Neethling strain vs. heterologous Goat Pox vaccine.
    - **AI Detection System:** Explains MobileNetV2 architecture, 94.16% test accuracy, Grad-CAM heatmaps, and INT8 edge quantization.
    - **Supportive Care & Helplines:** NSAIDs, wound dressing, national 24x7 emergency helpline **1962**.
  - **Step 6: Future Roadmap & Improvements:**
    1. *Local Quantized Small Language Models (SLMs):* Run Llama-3.2-1B-Instruct or Gemma-2-2B offline via ONNX Runtime GenAI for natural language dialogue.
    2. *Offline Vector RAG:* Local ChromaDB / FAISS indexed with FAO, WOAH, and ICAR field manuals.
    3. *Multilingual Speech Recognition:* Whisper + Piper offline voice pipeline for regional farmers.
    4. *Unified Image-to-Chat Triage:* Ingest cattle lesion images directly inside the conversational feed for real-time Grad-CAM discussion.
    5. *Offline Telemetry Sync:* Local SQLite queue syncing with district veterinary polyclinics upon reconnecting.

---

### 🗺️ Tab 3: GIS Outbreak Surveillance & Epidemic Tracking (`gis_outbreak.py`)

- **Interactive Geo-Spatial Mapping:**
  - Real-time epidemiological telemetry across Karnataka dairy belts (Haveri, Dharwad, Belagavi, Mysuru, Shivamogga, Ballari, etc.) and national transmission corridors (Gujarat, Rajasthan, Maharashtra, Punjab).
- **Dual Visual Display Modes:**
  - 🔴 **Epidemiological Risk Bubble Map (`px.scatter_map`):** Dynamic bubble markers scaled by active livestock cases and color-coded by epidemiological risk tier (`Critical Hotspot`, `Moderate Alert`, `Controlled / Vigilance`).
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

### 📊 Tab 5: Model Benchmarks & Edge Compression Analysis

- **CNN Architectures Benchmark:**
  - Rigorous comparative analysis of **6 leading Convolutional Neural Network architectures** fine-tuned on clinical LSD datasets.
  - Interactive Plotly bar charts of validation accuracy and loss convergence.
- **⚡ Edge Model Compression & Mobile Deployment Benchmarks:**
  - Evaluates compression, file size reduction, and CPU latency across **Keras**, **TensorFlow Lite (Float32 & INT8 Quantized)**, and **ONNX Runtime**.

| Model Runtime Engine | Model File | Model Size (MB) | Compression Ratio | CPU Latency | Test Accuracy | Target Deployment Hardware | Internet Required |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| ⚡ **TFLite (INT8 Quantized)** | `lsd_mobilenetv2_quantized.tflite` | **2.73 MB** | **87.6% (8.1x smaller)** | **5.5 ms** | **94.16%** | **Budget Android phones (<$100), Raspberry Pi 4/5, Field Kiosks** | ❌ **No (100% Offline)** |
| 📱 **TFLite (Float32)** | `lsd_mobilenetv2.tflite` | **9.73 MB** | **55.8% (2.3x smaller)** | **9.3 ms** | **94.16%** | **Mid-tier Smartphones, Android Tablets, Flutter apps** | ❌ **No (100% Offline)** |
| 🌐 **ONNX Runtime** | `lsd_mobilenetv2.onnx` | **9.76 MB** | **55.6% (2.3x smaller)** | **4.9 ms** | **94.16%** | **Cross-Platform (iOS, Windows, WebAssembly, Embedded Linux)** | ❌ **No (100% Offline)** |
| 🧠 **TensorFlow / Keras** | `trained_lsd_mobilenetv2.keras` | 22.00 MB | Baseline (1.0x) | 32.0 ms | 94.16% | Cloud Servers, High-Performance Workstations | Optional (Requires full TF) |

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
# 1. High-speed Offline TFLite prediction (Quantized INT8 - 2.7MB, 5.5ms CPU latency)
python predict.py assets/Lumpy-Skin-Disease.jpg --tflite

# 2. Cross-platform Offline ONNX Runtime prediction (4.9ms CPU latency)
python predict.py assets/Lumpy-Skin-Disease.jpg --onnx

# 3. Prediction with Grad-CAM visual lesion heatmap export
python predict.py assets/Lumpy-Skin-Disease.jpg --gradcam

# 4. Prediction with certified PDF clinical diagnostic report generation
python predict.py assets/Lumpy-Skin-Disease.jpg --pdf report.pdf --animal-id COW-KA-421

# 5. Verify on healthy cattle control
python predict.py assets/Normal-Skin-Sample.jpg --tflite
```

### ⚡ Converting & Exporting Edge Models (`edge_converter.py`)
To re-export or benchmark the compressed models:
```bash
python edge_converter.py
```

---

## 📶 Testing 100% Offline Mode (Without Wi-Fi / Internet)

The web application and AI inference engines run completely on your local computer's hardware without needing any internet connection:

1. **Launch the Web App:**
   ```bash
   streamlit run app.py
   ```
2. **Turn Wi-Fi OFF:** Turn off Wi-Fi or enable Airplane Mode on your device.
3. **Open Browser:** Navigate to `http://localhost:8501`.
4. **Run Diagnostics:** Upload any cow photo or use your webcam. It executes locally in **~5 milliseconds** using the **2.73 MB** TensorFlow Lite model, displays the **📶 100% Offline Mode Active** badge, and generates certified PDF reports with zero internet access!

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
├── app.py                      # Full-featured Streamlit Diagnostic, Edge & GIS Web Application
├── chatbot.py                  # Module 2: 100% Offline Retrieval-Based LSD Information Assistant
├── offline_inference.py        # High-Speed Offline Inference Engine (TFLite & ONNX Runtime)
├── edge_converter.py           # Model Compression & Edge Quantization Pipeline (INT8 TFLite & ONNX)
├── clinical_report.py          # ReportLab PDF Clinical Diagnostic Certificate Generator
├── gis_outbreak.py             # GIS Outbreak Surveillance Engine & Plotly Mapping Pipeline
├── vet_hospitals.py            # Veterinary Hospital Locator, Haversine Engine & Direct Dial
├── predict.py                  # Standalone CLI prediction tool (--tflite, --onnx, --gradcam & --pdf)
├── train_model.py              # MobileNetV2 transfer learning training pipeline
├── requirements.txt            # Python dependencies (TensorFlow, TFLite, ONNX, Streamlit, Plotly)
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
├── models_weights/             # Compressed edge models & base weights
│   ├── trained_lsd_mobilenetv2.keras       # Baseline fine-tuned MobileNetV2 (22.0 MB)
│   ├── lsd_mobilenetv2_quantized.tflite   # INT8 Dynamic-Range Quantized TFLite (2.73 MB, 5.5ms)
│   ├── lsd_mobilenetv2.tflite             # Float32 Mobile TFLite model (9.73 MB)
│   └── lsd_mobilenetv2.onnx               # Universal Cross-Platform ONNX Runtime model (9.76 MB)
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
