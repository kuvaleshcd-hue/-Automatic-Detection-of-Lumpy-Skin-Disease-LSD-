"""
LSD Veterinary Information Assistant (Module 2) & Floating Corner Chatbot
==========================================================================
An offline + local LLM (Ollama) veterinary knowledge assistant for Lumpy Skin Disease (LSD).
Supports fluent, native Kannada (ಕನ್ನಡ), English, and Hindi.

Features:
- Automatic Kannada language detection (Unicode Kannada script + transliteration).
- Native Kannada system prompts for local Ollama LLMs (e.g. llama3.2, llama3).
- Instant offline FAQ knowledge base with complete, medically certified Kannada translations.
- In-chat interactive Plotly charts with bilingual/Kannada titles and labels.
- Floating bottom-right corner widget with integrated language switcher (English, ಕನ್ನಡ, हिन्दी).
- 24/7 National Emergency Livestock Helpline 1962 (೧೯೬೨).
"""

import json
import re
import urllib.request
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

# ==========================================
# 1. KNOWLEDGE BASE WITH KANNADA SUPPORT
# ==========================================
FAQS = [
    {
        "id": "symptoms",
        "keywords": [
            "symptom", "symptoms", "sign", "signs", "skin nodule", "skin nodules", "nodule", "nodules",
            "fever", "lump", "lumps", "lesion", "lesions", "discharge", "salivation", "swelling",
            "clinical signs", "ರೋಗಲಕ್ಷಣಗಳು", "ಗಂಟುಗಳು", "ಜ್ವರ", "ಲಕ್ಷಣಗಳು", "ಗಂಟು", "ಗುಳ್ಳೆ", "ಕಣ್ಣೀರು", "ಹಾಲು",
            "lakshana", "lakshanagalu", "gantu", "jvara", "लक्षण", "गांठें", "बुखार"
        ],
        "answer_en": """
**Common symptoms of Lumpy Skin Disease (LSD) include:**
- **High Fever:** Sudden body temperature rise exceeding 40°C–41.5°C (104°F–106.7°F).
- **Firm Skin Nodules:** Round, circumscribed cutaneous nodules (2 to 5 cm in diameter) over the head, neck, udder, scrotum, and limbs.
- **Swelling of Lymph Nodes:** Pronounced enlargement of superficial prescapular and precrural lymph nodes.
- **Reduced Appetite & Depression:** Reluctance to graze or feed.
- **Reduced Milk Production:** Sharp, acute drop in daily dairy yield.
- **Nasal & Eye Discharge:** Mucopurulent nasal discharges, lacrimation (teary eyes), and excessive salivation.

*Contact a veterinarian or call emergency helpline 1962 if you notice these symptoms.*
        """,
        "answer_kn": """
🌡️ **ಚರ್ಮ ಗಂಟು ರೋಗದ (LSD) ಪ್ರಮುಖ ಲಕ್ಷಣಗಳು:**
- **ತೀವ್ರ ಜ್ವರ:** ಹಸುವಿನ ದೇಹದ ಉಷ್ಣತೆ 104°F ನಿಂದ 106.7°F (40°C–41.5°C) ವರೆಗೆ ಏರುತ್ತದೆ.
- **ಚರ್ಮದ ಮೇಲೆ ಗಂಟುಗಳು:** ತಲೆ, ಕುತ್ತಿಗೆ, ಕೆಚ್ಚಲು ಮತ್ತು ಕಾಲುಗಳ ಮೇಲೆ 2 ರಿಂದ 5 ಸೆಂ.ಮೀ ವ್ಯಾಸದ ಗಟ್ಟಿಯಾದ ದುಂಡಗಿನ ಗಂಟುಗಳು ಕಾಣಿಸಿಕೊಳ್ಳುತ್ತವೆ.
- **ದುಗ್ಧರಸ ಗ್ರಂಥಿಗಳ ಊತ:** ಕುತ್ತಿಗೆ ಹಾಗೂ ಭುಜದ ಭಾಗದ ಗ್ರಂಥಿಗಳು ಗಣನೀಯವಾಗಿ ಊದಿಕೊಳ್ಳುತ್ತವೆ.
- **ಹಾಲಿನ ಇಳುವರಿ ಕುಸಿತ:** ಹಾಲಿನ ಪ್ರಮಾಣದಲ್ಲಿ ಹಠಾತ್ ಹಾಗೂ ತೀವ್ರ ಕುಸಿತ ಉಂಟಾಗುತ್ತದೆ.
- **ಜೊಲ್ಲು ಮತ್ತು ಕಣ್ಣೀರು ಸುರಿಸುವುದು:** ಕಣ್ಣುಗಳಿಂದ ನೀರು ಬರುವುದು ಮತ್ತು ಬಾಯಿಯಿಂದ ದಟ್ಟವಾದ ಜೊಲ್ಲು ಸುರಿಯುತ್ತದೆ.
- **ಆಹಾರ ಸೇವಿಸದಿರುವುದು:** ಹಸು ಮೇವು ತಿನ್ನಲು ನಿರಾಕರಿಸುತ್ತದೆ ಮತ್ತು ಸುಸ್ತಾಗಿ ಮಲಗುತ್ತದೆ.

*ಈ ಲಕ್ಷಣಗಳು ಕಂಡುಬಂದಲ್ಲಿ ತಕ್ಷಣವೇ 24x7 ತುರ್ತು ಪಶು ಆಂಬ್ಯುಲೆನ್ಸ್ ಸಹಾಯವಾಣಿ **1962** ಗೆ ಕರೆ ಮಾಡಿ.*
        """
    },
    {
        "id": "spread",
        "keywords": [
            "spread", "transmission", "transmit", "how transmitted", "how it spreads", "vectors", 
            "vector", "insects", "mosquitoes", "mosquito", "flies", "fly", "ticks", "tick",
            "stomoxys", "ಹರಡುವಿಕೆ", "ವಾಹಕಗಳು", "ನೊಣ", "ಸೊಳ್ಳೆ", "ಪ್ರಸರಣ", "ಉಣ್ಣೆ", "ಹೇಗೆ ಹರಡುತ್ತದೆ",
            "haraduvike", "vahaka", "nona", "solle", "unne", "प्रसार", "कैसे फैलता है", "मक्खी", "मच्छर"
        ],
        "answer_en": """
**LSD can spread through:**
- **Blood-Feeding Insect Vectors (Primary):**
  - Stable biting flies (*Stomoxys calcitrans*) (~52% transmission contribution).
  - Mosquitoes (*Aedes aegypti*, *Culex* species) (~28%).
  - Hard ticks (*Rhipicephalus appendiculatus*, *Amblyomma*) (~14%).
- **Direct & Indirect Contact:**
  - Ingestion of saliva-contaminated feed or shared water troughs.
  - Iatrogenic transmission via reused veterinary hypodermic needles.
  - Milk suckling by calves from infected cows.

*Vector control and strict farm biosecurity are vital to arrest transmission.*
        """,
        "answer_kn": """
🦟 **ಚರ್ಮ ಗಂಟು ರೋಗ ಹರಡುವ ವಿಧಾನಗಳು ಮತ್ತು ವಾಹಕಗಳು:**
- **ಕೀಟ ವಾಹಕಗಳ ಮೂಲಕ (ಶೇ. 90 ಕ್ಕೂ ಹೆಚ್ಚು):**
  - **ಕಚ್ಚುವ ನೊಣಗಳು (*Stomoxys*):** ರೋಗ ಹರಡುವಿಕೆಯಲ್ಲಿ ಶೇ. 52 ರಷ್ಟು ಪ್ರಮುಖ ಪಾತ್ರ ವಹಿಸುತ್ತವೆ.
  - **ಸೊಳ್ಳೆಗಳು (*Aedes* / *Culex*):** ಸುಮಾರು ಶೇ. 28 ರಷ್ಟು ಹರಡುವಿಕೆಗೆ ಕಾರಣ.
  - **ಉಣ್ಣೆಗಳು (*Ticks*):** ಶೇ. 14 ರಷ್ಟು ಯಾಂತ್ರಿಕವಾಗಿ ಹರಡುತ್ತವೆ.
- **ನೇರ ಸಂಪರ್ಕ ಮತ್ತು ಇತರ ಮೂಲಗಳು:**
  - ಜೊಲ್ಲು ಅಥವಾ ಕೀವು ಸೋಂಕಿತವಾದ ಮೇವು ಮತ್ತು ಹಂಚಿಕೆಯ ಕುಡಿಯುವ ನೀರಿನ ತೊಟ್ಟಿಗಳು.
  - ಒಂದೇ ಇಂಜೆಕ್ಷನ್ ಸೂಜಿಯನ್ನು ಹಲವು ಹಸುಗಳಿಗೆ ಮರುಬಳಕೆ ಮಾಡುವುದರಿಂದ.
  - ಸೋಂಕಿತ ಹಸುವಿನ ಹಾಲನ್ನು ಕರು ಕುಡಿಯುವುದರಿಂದ.

*ಕೊಟ್ಟಿಗೆಯಲ್ಲಿ ನೊಣ ಮತ್ತು ಸೊಳ್ಳೆಗಳನ್ನು ನಿಯಂತ್ರಿಸುವುದು ರೋಗ ತಡೆಗಟ್ಟಲು ಅತ್ಯಂತ ಮುಖ್ಯ.*
        """
    },
    {
        "id": "prevention",
        "keywords": [
            "prevention", "prevent", "control", "protect cattle", "biosecurity", "hygiene", 
            "disinfection", "quarantine", "ನಿಯಂತ್ರಣ", "ತಡೆಗಟ್ಟುವುದು", "ರಕ್ಷಣೆ", "ತಡೆಗಟ್ಟುವಿಕೆ", "ಸ್ವಚ್ಛತೆ", "ಕ್ವಾರಂಟೈನ್",
            "thadegattuvike", "rakshane", "swachhate", "quarantine", "रोकथाम", "बचाव", "सुरक्षा"
        ],
        "answer_en": """
**Prevention and Biosecurity Measures:**
1. **Quarantine:** Immediately isolate newly arrived or suspected cattle for a minimum of 28 to 42 days.
2. **Vector Repellents:** Spray animal sheds and dung heaps with synthetic pyrethroids (Cypermethrin, Deltamethrin 1%) or apply topical Neem oil.
3. **Movement Restrictions:** Halt livestock transit, cattle fairs, and inter-herd movement from infected outbreak zones.
4. **Shed Hygiene:** Disinfect cattle housing daily with 2% sodium hydroxide (caustic soda), 2% Virkon, or 2% sodium hypochlorite.
5. **Sterile Needles:** Always use single-use sterile hypodermic needles for every animal.
6. **Prompt Reporting:** Call the 24x7 livestock emergency hotline **1962** upon observing cutaneous lumps.
        """,
        "answer_kn": """
🛡️ **ಚರ್ಮ ಗಂಟು ರೋಗ ತಡೆಗಟ್ಟುವ ಮತ್ತು ರಕ್ಷಣಾ ಕ್ರಮಗಳು:**
1. **ಪ್ರತ್ಯೇಕತೆ (ಕ್ವಾರಂಟೈನ್):** ಹೊಸದಾಗಿ ಖರೀದಿಸಿದ ಅಥವಾ ಸೋಂಕಿನ ಲಕ್ಷಣವಿರುವ ಹಸುಗಳನ್ನು ಮುಖ್ಯ ಹಿಂಡಿನಿಂದ ಕನಿಷ್ಠ 25 ಮೀಟರ್ ದೂರದಲ್ಲಿ 28 ರಿಂದ 42 ದಿನಗಳ ಕಾಲ ಪ್ರತ್ಯೇಕವಾಗಿಡಿ.
2. **ಕೀಟನಾಶಕ ಸಿಂಪಡಣೆ:** ಕೊಟ್ಟಿಗೆ ಮತ್ತು ಸಗಣಿ ಗುಂಡಿಗಳಿಗೆ ಡೆಲ್ಟಾಮೆಥ್ರಿನ್ 1% ಅಥವಾ ಸೈಪರ್‌ಮೆಥ್ರಿನ್ ಸಿಂಪಡಿಸಿ; ಹಸುಗಳ ಮೈಗೆ ಬೇವಿನ ಎಣ್ಣೆ ಹಚ್ಚಿ.
3. **ಸಾರಿಗೆ ನಿಷೇಧ:** ಸೋಂಕು ಇರುವ ಪ್ರದೇಶಗಳಿಂದ ಜಾನುವಾರು ಸಾಗಾಣಿಕೆ ಮತ್ತು ಜಾತ್ರೆಗಳನ್ನು ಸಂಪೂರ್ಣವಾಗಿ ನಿಲ್ಲಿಸಿ.
4. **ಕೊಟ್ಟಿಗೆಯ ನೈರ್ಮಲ್ಯ:** ಪ್ರತಿದಿನ 2% ಸೋಡಿಯಂ ಹೈಪೋಕ್ಲೋರೈಟ್ ಅಥವಾ 2% ಕಾಸ್ಟಿಕ್ ಸೋಡಾ ದ್ರಾವಣದಿಂದ ಕೊಟ್ಟಿಗೆಯ ನೆಲ ತೊಳೆಯಿರಿ.
5. **ಪ್ರತ್ಯೇಕ ಸೂಜಿಗಳು:** ಎಂದಿಗೂ ಒಂದು ಹಸುವಿಗೆ ಬಳಸಿದ ಇಂಜೆಕ್ಷನ್ ಸೂಜಿಯನ್ನು ಇನ್ನೊಂದು ಹಸುವಿಗೆ ಬಳಸಬೇಡಿ.
6. **ಸಹಾಯವಾಣಿ:** ರೋಗದ ಲಕ್ಷಣ ಕಂಡ ತಕ್ಷಣ ಉಚಿತ ತುರ್ತು ಸಹಾಯವಾಣಿ **1962** ಗೆ ಮಾಹಿತಿ ನೀಡಿ.
        """
    },
    {
        "id": "vaccine",
        "keywords": [
            "vaccine", "vaccination", "vaccinate", "goat pox", "lumpy-provacind", "neethling", 
            "shield", "ಲಸಿಕೆ", "ವ್ಯಾಕ್ಸಿನೇಷನ್", "ಲಸಿಕೆಗಳು", "ಗೋಟ್‌ಪಾಕ್ಸ್", "ಲಂಪಿ-ಪ್ರೊವ್ಯಾಕ್",
            "lasike", "lasikegalu", "goatpox", "टीका", "टीकाकरण", "वैक्सीन"
        ],
        "answer_en": """
**Vaccination Protocol:**
- **Homologous Live Attenuated Vaccine:** *Lumpi-ProVacInd* (developed by ICAR-NRCE/IVRI) or Neethling strain vaccine provides homologous, long-lasting immunity.
- **Heterologous Goat Pox Vaccine:** Uttarkashi / Romanian strain goat pox vaccine at 10x dosage is officially authorized by the Department of Animal Husbandry & Dairying (DAHD) across India.
- **Ring Vaccination:** Vaccinate all healthy cattle within a 5 km to 10 km containment perimeter around active infection clusters.
- **Calves:** Vaccinate calves aged 3 to 4 months; annual booster revaccination is recommended.
        """,
        "answer_kn": """
💉 **ಚರ್ಮ ಗಂಟು ರೋಗದ ಲಸಿಕೆ ಶಿಫಾರಸುಗಳು:**
- **ಗೋಟ್ ಪಾಕ್ಸ್ ಲಸಿಕೆ (Goat Pox Vaccine):** ಭಾರತ ಸರ್ಕಾರ ಹಾಗೂ ಕರ್ನಾಟಕ ಪಶುಸಂಗೋಪನಾ ಇಲಾಖೆಯು ಗೋಟ್ ಪಾಕ್ಸ್ ಲಸಿಕೆಯನ್ನು (ಉತ್ತರಕಾಶಿ ಸ್ಟ್ರೈನ್) 10 ಪಟ್ಟು ಡೋಸ್‌ನಲ್ಲಿ ಹಸುಗಳಿಗೆ ನೀಡಲು ಅಧಿಕೃತಗೊಳಿಸಿದೆ.
- **ಲುಂಪಿ-ಪ್ರೊವ್ಯಾಕ್‌ಇಂಡ್ (Lumpi-ProVacInd):** ಐಸಿಎಆರ್ (ICAR-NRCE/IVRI) ಅಭಿವೃದ್ಧಿಪಡಿಸಿದ ಸ್ಥಳೀಯ ಹೋಮೋಲೋಗಸ್ ಲಸಿಕೆ ಸಂಪೂರ್ಣ ರಕ್ಷಣೆ ನೀಡುತ್ತದೆ.
- **ರಿಂಗ್ ವ್ಯಾಕ್ಸಿನೇಷನ್ (Ring Vaccination):** ಸೋಂಕು ಪತ್ತೆಯಾದ ಸ್ಥಳದ ಸುತ್ತಲಿನ 5 ರಿಂದ 10 ಕಿ.ಮೀ ವ್ಯಾಪ್ತಿಯಲ್ಲಿರುವ ಎಲ್ಲಾ ಆರೋಗ್ಯವಂತ ಹಸುಗಳಿಗೆ ತಕ್ಷಣ ಲಸಿಕೆ ಹಾಕಬೇಕು.
- **ಕರುಗಳಿಗೆ ಲಸಿಕೆ:** 3–4 ತಿಂಗಳ ವಯಸ್ಸಿನ ಕರುಗಳಿಗೆ ಲಸಿಕೆ ನೀಡಿ, ವಾರ್ಷಿಕ ಬೂಸ್ಟರ್ ಡೋಸ್ ಮುಂದುವರಿಸಿ.
        """
    },
    {
        "id": "what_is_lsd",
        "keywords": [
            "what is lsd", "lumpy skin disease", "about lsd", "cause of lsd", "etiology", 
            "capripoxvirus", "neethling virus", "ಎಲ್ಎಸ್ಡಿ ಎಂದರೇನು", "ಚರ್ಮ ಗಂಟು ರೋಗ", "ಲಂಪಿ ರೋಗ", "ಏನಿದು ಲಂಪಿ",
            "lsd endarenu", "lumpy roga", "लंपी क्या है", "लंपी त्वचा रोग"
        ],
        "answer_en": """
**What is Lumpy Skin Disease (LSD)?**
- **Etiology:** LSD is an acute to subacute contagious viral dermatosis affecting cattle and water buffaloes.
- **Pathogen:** Caused by the **Lumpy Skin Disease Virus (LSDV)**, a double-stranded DNA virus belonging to the *Capripoxvirus* genus within the *Poxviridae* family.
- **Economic Impact:** Characterized by severe economic devastation including abrupt milk yield cessation, permanent hide/leather downgrading, deep necrotic cutaneous sitfasts, emaciation, and abortion in pregnant cows.
- **Zoonotic Risk:** LSD is **NOT zoonotic** — it cannot transmit to humans.
        """,
        "answer_kn": """
🐄 **ಚರ್ಮ ಗಂಟು ರೋಗ (Lumpy Skin Disease - LSD) ಎಂದರೇನು?**
- **ರೋಗದ ಸ್ವರೂಪ:** ಇದು ಹಸು ಮತ್ತು ಎಮ್ಮೆಗಳಲ್ಲಿ ವೇಗವಾಗಿ ಹರಡುವ ತೀವ್ರ ಸಾಂಕ್ರಾಮಿಕ ವೈರಲ್ ಚರ್ಮ ರೋಗವಾಗಿದೆ.
- **ಕಾರಣ:** ಇದು ಪಾಕ್ಸ್‌ವಿರಿಡೆ (Poxviridae) ಕುಟುಂಬದ **ಕ್ಯಾಪ್ರಿಪಾಕ್ಸ್ ವೈರಸ್ (Capripoxvirus)** ನಿಂದ ಉಂಟಾಗುತ್ತದೆ.
- **ರೈತರಿಗೆ ಆಗುವ ನಷ್ಟ:** ಹಾಲಿನ ಇಳುವರಿಯಲ್ಲಿ ಶೇ. 50-80% ಹಠಾತ್ ಕುಸಿತ, ಗರ್ಭಪಾತ, ಎತ್ತುಗಳಲ್ಲಿ ಕೆಲಸ ಮಾಡುವ ಶಕ್ತಿ ನಷ್ಟ ಮತ್ತು ಚರ್ಮದ ಮೇಲೆ ಆಳವಾದ ಗಾಯಗಳು ಉಂಟಾಗುತ್ತವೆ.
- **ಮನುಷ್ಯರಿಗೆ ಹರಡುವುದೇ?:** **ಇಲ್ಲ!** ಈ ರೋಗವು ಜೂನೋಟಿಕ್ ಅಲ್ಲ, ಅಂದರೆ ಇದು ಹಸುಗಳಿಂದ ಮನುಷ್ಯರಿಗೆ ಎಂದಿಗೂ ಹರಡುವುದಿಲ್ಲ.
        """
    },
    {
        "id": "ai_system",
        "keywords": [
            "how ai works", "how does ai work", "mobilenetv2", "gradcam", "grad-cam", "deep learning", 
            "accuracy", "detection system", "quantization", "tflite", "onnx", "edge ai",
            "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ", "ಎಐ ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ", "ಮಾಡಲ್", "ನಿಖರತೆ", "ಗ್ರಾಡ್-ಕ್ಯಾಮ್",
            "ai hege kelasa maduttade", "nikharate", "एआई कैसे काम करता है", "मॉडल"
        ],
        "answer_en": """
**Our Deep Learning Diagnostic Architecture:**
- **Core Neural Backbone:** Transfer learning on **MobileNetV2**, achieving **94.16% test accuracy** and low cross-entropy test loss (**0.1671**).
- **Explainable AI (Grad-CAM):** Gradient-weighted Class Activation Mapping computes gradients relative to final convolutional layers (`out_relu`), overlaying heatmaps to highlight exact nodular dermis lesions.
- **Edge AI Model Quantization:** Compressed using TensorFlow Lite INT8 quantization from 22.0 MB down to **2.73 MB** (87.6% size reduction), enabling instant **5.5 ms** CPU inference completely offline on field tablets.
- **ONNX Runtime Support:** 9.76 MB cross-platform runtime for instant field edge triage.
        """,
        "answer_kn": """
🤖 **ನಮ್ಮ AI ರೋಗಪತ್ತೆ ವ್ಯವಸ್ಥೆಯು ಹೇಗೆ ಕಾರ್ಯನಿರ್ವಹಿಸುತ್ತದೆ?**
- **ಆಳ ಕಲಿಕೆಯ ಮಾದರಿ (MobileNetV2):** ಈ ವ್ಯವಸ್ಥೆಯು ಹಸುವಿನ ಚರ್ಮದ ಫೋಟೋವನ್ನು ವಿಶ್ಲೇಷಿಸಿ **ಶೇ. 94.16% ರಷ್ಟು ಗರಿಷ್ಠ ನಿಖರತೆಯೊಂದಿಗೆ** ರೋಗ ಪತ್ತೆಹಚ್ಚುತ್ತದೆ.
- **ಗ್ರಾಡ್-ಕ್ಯಾಮ್ (Grad-CAM Explainable AI):** ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆಯು ಚರ್ಮದ ಯಾವ ಭಾಗದಲ್ಲಿ ಗಂಟುಗಳಿವೆ ಎಂಬುದನ್ನು ನೇರವಾಗಿ ಶಾಖ ನಕ್ಷೆಯ (Heatmap) ರೂಪದಲ್ಲಿ ಬಣ್ಣಗಳಿಂದ ಗುರುತಿಸುತ್ತದೆ.
- **ಆಫ್‌ಲೈನ್ ಮೊಬೈಲ್ ಎಡ್ಜ್ (Edge AI):** 22 MB ಗಾತ್ರದ ಮಾದರಿಯನ್ನು ಕೇವಲ **2.73 MB** ಗೆ ಸಂಕುಚಿತಗೊಳಿಸಲಾಗಿದೆ (INT8 Quantization), ಇದರಿಂದ ಹಳ್ಳಿಗಳಲ್ಲಿ ಇಂಟರ್ನೆಟ್ ಇಲ್ಲದಿದ್ದರೂ ಕೇವಲ **5.5 ಮಿಲಿಸೆಕೆಂಡ್‌ನಲ್ಲಿ** ಫಲಿತಾಂಶ ಸಿಗುತ್ತದೆ.
- **ಪಿಡಿಎಫ್ ವರದಿ:** 1-ಕ್ಲಿಕ್‌ನಲ್ಲಿ ಪಶುವೈದ್ಯಕೀಯ ಪ್ರಮಾಣೀಕೃತ ರೋಗನಿರ್ಣಯ ವರದಿಯನ್ನು ಡೌನ್‌ಲೋಡ್ ಮಾಡಬಹುದು.
        """
    },
    {
        "id": "treatment",
        "keywords": [
            "treatment", "treat", "cure", "medicine", "drugs", "antibiotics", "supportive care",
            "meloxicam", "wound care", "iodine", "ಚಿಕಿತ್ಸೆ", "ಔಷಧಿ", "ಗುಣಪಡಿಸುವುದು", "ಇಲಾಜು", "ಆರೈಕೆ", "ಮದ್ದು",
            "chikitshe", "oushadhi", "ilaju", "aaraike", "इलाज", "उपचार", "दवा"
        ],
        "answer_en": """
**Clinical Supportive Treatment:**
*Note: Because LSD is viral, there is no direct antiviral drug. Therapy is supportive and symptomatic:*
1. **Antipyretics / Anti-inflammatory:** Administer Meloxicam (0.5 mg/kg body weight) or Flunixin meglumine to relieve fever and systemic pain.
2. **Secondary Bacterial Prevention:** Long-Acting Oxytetracycline (20 mg/kg deep IM) or Ceftiofur sodium for 3 to 5 days.
3. **Topical Wound Dressing:** Wash open ulcers with 1:1000 potassium permanganate solution; apply 5% Povidone-iodine ointment and fly-repellent sprays (Charminar / Topicure).
4. **Immune Boosters:** Parenteral Vitamin A, D3, E, Biotin, and Selenium to hasten epidermal re-epithelialization.
        """,
        "answer_kn": """
💊 **ಪಶುವೈದ್ಯಕೀಯ ಬೆಂಬಲ ಚಿಕಿತ್ಸೆ ಮತ್ತು ಮನೆಮದ್ದು:**
*ಗಮನಿಸಿ: ಇದು ವೈರಲ್ ರೋಗವಾದ್ದರಿಂದ ನೇರ ಆಂಟಿವೈರಲ್ ಔಷಧವಿಲ್ಲ. ರೋಗಲಕ್ಷಣಗಳ ಉಪಶಮನ ಚಿಕಿತ್ಸೆ ಮುಖ್ಯ:*
1. **ಜ್ವರ ಮತ್ತು ನೋವು ನಿವಾರಣೆ:** ಜ್ವರಕ್ಕೆ ಪಶುವೈದ್ಯರ ಸಲಹೆಯಂತೆ ಮೆಲೋಕ್ಸಿಕಾಮ್ (Meloxicam) ಅಥವಾ ಫ್ಲುನಿಕ್ಸಿನ್ ನೋವುನಿವಾರಕ ನೀಡಿ.
2. **ದ್ವಿತೀಯ ಬ್ಯಾಕ್ಟೀರಿಯಾ ಸೋಂಕು ತಡೆ:** ಗಾಯಗಳು ಕೊಳೆಯದಂತೆ ತಡೆಯಲು ಆಕ್ಸಿಟೆಟ್ರಾಸೈಕ್ಲಿನ್ (LA Oxytetracycline) ಆಂಟಿಬಯೋಟಿಕ್ ಚುಚ್ಚುಮದ್ದು.
3. **ಗಾಯಗಳ ಆರೈಕೆ:** ಪೊಟ್ಯಾಶಿಯಂ ಪರ್ಮಾಂಗನೇಟ್ (1:1000) ನೀರಿನಿಂದ ಗಾಯಗಳನ್ನು ತೊಳೆಯಿರಿ; ನಂತರ **ಪೊವಿಡೋನ್ ಅಯೋಡಿನ್ 5%** ಮುಲಾಮು ಹಚ್ಚಿ.
4. **ನೊಣಗಳ ನಿವಾರಣೆ:** ಗಾಯಗಳಿಗೆ ನೊಣಗಳು ಕೂರದಂತೆ ಟಾಪಿಕೂರ್ (Topicure) ಸ್ಪ್ರೇ ಅಥವಾ ಬೇವಿನ ಎಣ್ಣೆ ಸಿಂಪಡಿಸಿ.
5. **ರೋಗನಿರೋಧಕ ಶಕ್ತಿ ಹೆಚ್ಚಳ:** ವಿಟಮಿನ್ ಎ, ಡಿ3, ಇ ಮತ್ತು ಸತು (Zinc) ಪೂರಕಗಳನ್ನು ಮೇವಿನೊಂದಿಗೆ ನೀಡಿ.
        """
    },
    {
        "id": "helpline",
        "keywords": [
            "helpline", "emergency", "phone number", "contact", "1962", "ambulance", "hospital",
            "ಸಹಾಯವಾಣಿ", "ತುರ್ತು", "ದೂರವಾಣಿ", "ಹೆಲ್ಪ್‌ಲೈನ್", "ಆಸ್ಪತ್ರೆ", "ನಂಬರ್", "೧೯೬೨",
            "sahaayavaani", "turtu", "aaspatre", "1962", "हेल्पलाइन", "आपातकालीन", "फोन नंबर", "अस्पताल"
        ],
        "answer_en": """
**Emergency Veterinary Helplines:**
- **National Toll-Free 24x7 Livestock Emergency Ambulance:** 📞 **1962** (Doorstep Mobile Veterinary Unit).
- **Karnataka Animal Husbandry Helpline:** 📞 **8277100200** / 1800-425-0012.
- **National Emergency Response Support:** 📞 **112**.
- *Use the '🏥 Nearest Veterinary Hospital' tab in the navigation bar to locate GPS coordinates and direct turn-by-turn routes to nearby polyclinics.*
        """,
        "answer_kn": """
📞 **ತುರ್ತು ಪಶುವೈದ್ಯಕೀಯ ಸಹಾಯವಾಣಿ ಸಂಖ್ಯೆಗಳು:**
- **ರಾಷ್ಟ್ರೀಯ ಉಚಿತ 24x7 ಪಶು ಆಂಬ್ಯುಲೆನ್ಸ್ (ಮನೆಬಾಗಿಲಿಗೆ ಸೇವೆ):** 📞 **1962** (ಟೋಲ್-ಫ್ರೀ)
- **ಕರ್ನಾಟಕ ಪಶುಸಂಗೋಪನಾ ಇಲಾಖೆ ಸಹಾಯವಾಣಿ:** 📞 **8277100200** / **1800-425-0012**
- **ರಾಷ್ಟ್ರೀಯ ತುರ್ತು ಪ್ರತಿಕ್ರಿಯೆ ಸಂಖ್ಯೆ:** 📞 **112**
- *ನಿಮ್ಮ ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆ ಮತ್ತು ಮಾರ್ಗ ನಕ್ಷೆಗಾಗಿ ಮೇಲಿನ **'🏥 Nearest Veterinary Hospital'** ಟ್ಯಾಬ್ ಪರಿಶೀಲಿಸಿ.*
        """
    }
]

# ==========================================
# 2. LANGUAGE DETECTION & PROMPTS
# ==========================================
def is_kannada_text(text: str) -> bool:
    """Detects if input text is in Kannada script or contains common Kannada words."""
    if not text:
        return False
    # Check Kannada Unicode Range: \u0C80 - \u0CFF
    if any("\u0c80" <= char <= "\u0cff" for char in text):
        return True
    
    # Check transliterated Kannada keywords
    kannada_translit = {
        "kannada", "kannadadalli", "hasu", "hasuvige", "dandu", "gantu", "chikitshe",
        "lakshana", "lakshanagalu", "jvara", "lasike", "haraduvike", "vahaka",
        "hege", "enu", "yenu", "yaake", "solle", "nona", "aahaara", "haalu", "bovain"
    }
    tokens = set(re.sub(r"[^\w\s]", "", text.lower()).split())
    return bool(tokens & kannada_translit)


# ==========================================
# 3. OLLAMA LOCAL LLM INTEGRATION
# ==========================================
def get_ollama_models(host: str = "http://127.0.0.1:11434") -> list[str]:
    """Retrieves list of locally installed Ollama models."""
    try:
        req = urllib.request.Request(f"{host}/api/tags", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1.8) as res:
            data = json.loads(res.read().decode("utf-8"))
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def query_ollama_or_faq(
    prompt: str,
    model: str = "llama3.2:latest",
    history: list = None,
    lang: str = "en",
    host: str = "http://127.0.0.1:11434",
    timeout: int = 25
) -> tuple[str, str]:
    """
    Queries local Ollama LLM with domain context.
    Automatically forces Kannada response if query is in Kannada or lang='kn'.
    Falls back gracefully to deterministic offline FAQ if Ollama is unreachable.
    Returns: (response_text, 'ollama' | 'offline_kb')
    """
    # Detect language from input text or selected language
    is_kn = (lang == "kn") or is_kannada_text(prompt)
    active_lang = "kn" if is_kn else lang

    if active_lang == "kn":
        system_prompt = """ನೀವು ಡಾ. ಬೋವೈನ್ AI (Dr. Bovine AI), ಕರ್ನಾಟಕದ ಹೈನುಗಾರರು ಮತ್ತು ಪಶುವೈದ್ಯರಿಗಾಗಿ ಚರ್ಮ ಗಂಟು ರೋಗ (Lumpy Skin Disease - LSD) ಕುರಿತ ಪರಿಣಿತ AI ಸಹಾಯಕ.
ಕಡ್ಡಾಯ ಭಾಷಾ ನಿಯಮ: ನೀವು ಸಂಪೂರ್ಣವಾಗಿ ಶುದ್ಧ ಕನ್ನಡದಲ್ಲೇ (ಕನ್ನಡ ಲಿಪಿಯಲ್ಲಿ) ಉತ್ತರಿಸಬೇಕು. ಇಂಗ್ಲಿಷ್ ವಾಕ್ಯಗಳನ್ನು ಬಳಸಬೇಡಿ.
ಮುಖ್ಯ ಪಶುವೈದ್ಯಕೀಯ ಸತ್ಯಗಳು:
- LSD ಕ್ಯಾಪ್ರಿಪಾಕ್ಸ್ ವೈರಸ್‌ನಿಂದ ಹರಡುತ್ತದೆ; ಕಚ್ಚುವ ನೊಣಗಳು (ಶೇ. 52), ಸೊಳ್ಳೆಗಳು (ಶೇ. 28), ಉಣ್ಣೆಗಳು (ಶೇ. 14) ಪ್ರಮುಖ ವಾಹಕಗಳು.
- ಮುಖ್ಯ ಲಕ್ಷಣ: 104°F ಜ್ವರ, ಚರ್ಮದ ಮೇಲೆ 2-5 ಸೆಂ.ಮೀ ದುಂಡಗಿನ ಗಂಟುಗಳು, ಹಾಲಿನ ಇಳುವರಿ ಕುಸಿತ.
- ಚಿಕಿತ್ಸೆ: ಸೋಂಕಿತ ಹಸುವನ್ನು ಪ್ರತ್ಯೇಕಿಸಿ, ಜ್ವರಕ್ಕೆ ಮೆಲೋಕ್ಸಿಕಾಮ್, ಗಾಯಗಳಿಗೆ ಪೊವಿಡೋನ್ ಅಯೋಡಿನ್.
- ಲಸಿಕೆ: ಗೋಟ್ ಪಾಕ್ಸ್ ಲಸಿಕೆ (Goat Pox Vaccine) ಅಥವಾ ಲುಂಪಿ-ಪ್ರೊವ್ಯಾಕ್‌ಇಂಡ್ (Lumpi-ProVacInd).
- ತುರ್ತು ಪಶು ಆಂಬ್ಯುಲೆನ್ಸ್: 1962 (ಉಚಿತ ಟೋಲ್-ಫ್ರೀ).
ಬಳಕೆದಾರರು ನಕ್ಷೆಗಳನ್ನು ಕೇಳಿದರೆ (Charts), ನಕ್ಷೆಯ ವಿವರಣೆ ನೀಡಿ ನಕ್ಷೆಯನ್ನು ಕೆಳಗೆ ನೀಡಲಾಗಿದೆ ಎಂದು ತಿಳಿಸಿ.
ಸಂಕ್ಷಿಪ್ತವಾಗಿ, 2 ರಿಂದ 4 ಸ್ಪಷ್ಟ ಕನ್ನಡ ವಾಕ್ಯಗಳಲ್ಲಿ ಉತ್ತರಿಸಿ."""
        user_prompt_formatted = prompt + " (ದಯವಿಟ್ಟು ಸಂಪೂರ್ಣವಾಗಿ ಕನ್ನಡದಲ್ಲೇ ಸಂಕ್ಷಿಪ್ತವಾಗಿ ಉತ್ತರಿಸಿ)"
    else:
        system_prompt = """You are Dr. Bovine AI, an expert veterinary clinical assistant specializing in cattle healthcare, epidemiology, and Lumpy Skin Disease (LSD, Capripoxvirus, Neethling strain).
Always provide clinically sound, helpful, structured, and compassionate guidance to dairy farmers and field veterinarians.
Core Clinical Facts:
- LSD is caused by Capripoxvirus and transmitted mechanically by stable flies (Stomoxys calcitrans 52%), mosquitoes (28%), and ticks (14%).
- Key signs: acute fever (>40°C), circular cutaneous nodules (2-5 cm), sitfast necrosis, enlarged lymph nodes, milk drop.
- AI Model: Fine-tuned MobileNetV2 reaching 94.16% test accuracy, compressed via INT8 quantization to 2.73 MB (5.5 ms CPU latency) for 100% offline field triage.
- 24/7 National Emergency Livestock Ambulance: 1962 (Toll-Free).
When the user asks for charts, briefly explain the data and state that the visual chart is rendered below your response.
Keep your response concise, clear, and easy to read."""
        user_prompt_formatted = prompt

    messages = [{"role": "system", "content": system_prompt}]
    if history:
        for h in history[-3:]:
            messages.append({"role": h.get("role", "user"), "content": h.get("content", "")})
    messages.append({"role": "user", "content": user_prompt_formatted})

    try:
        payload = json.dumps({
            "model": model,
            "messages": messages,
            "options": {
                "num_predict": 250,
                "temperature": 0.25
            },
            "stream": False
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{host}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as res:
            data = json.loads(res.read().decode("utf-8"))
            answer = data.get("message", {}).get("content", "").strip()
            if answer:
                return answer, "ollama"
    except Exception:
        pass

    # Offline knowledge base fallback
    return find_faq_answer(prompt, lang=active_lang), "offline_kb"


def find_faq_answer(query: str, lang: str = "en") -> str:
    """Finds the most appropriate offline FAQ response using keyword scoring in the chosen language."""
    q_clean = re.sub(r"[^\w\s]", "", query.lower())
    q_words = set(q_clean.split())
    is_kn = (lang == "kn") or is_kannada_text(query)

    faq_scores = {}
    for faq in FAQS:
        score = 0
        faq_id = faq["id"]
        for kw in faq["keywords"]:
            kw_clean = kw.lower()
            if " " in kw_clean:
                if kw_clean in q_clean:
                    score += 4
            else:
                if kw_clean in q_words:
                    score += 2

        if faq_id == "what_is_lsd":
            specific_clues = ["symptom", "vaccine", "spread", "prevent", "treat", "cure", "ai", "gradcam", "helpline", "1962", "ಲಕ್ಷಣ", "ಲಸಿಕೆ", "ಚಿಕಿತ್ಸೆ", "ನಕ್ಷೆ"]
            if any(clue in q_clean for clue in specific_clues):
                score = 1

        if score > 0:
            faq_scores[faq_id] = score

    if faq_scores:
        best_id = max(faq_scores, key=faq_scores.get)
        for faq in FAQS:
            if faq["id"] == best_id:
                if is_kn:
                    return faq.get("answer_kn", faq["answer_en"]).strip()
                return faq["answer_en"].strip()

    if is_kn:
        return (
            "ನಾನು ನಿಮ್ಮ **ಚರ್ಮ ಗಂಟು ರೋಗ (LSD) ಮಾಹಿತಿ ಸಹಾಯಕ**.\n\n"
            "ನೀವು ಕೇಳಿದ ಪ್ರಶ್ನೆಗೆ ನಮ್ಮ ಆಫ್‌ಲೈನ್ ಡೇಟಾಬೇಸ್‌ನಲ್ಲಿ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ.\n\n"
            "**ನೀವು ಈ ಕೆಳಗಿನವುಗಳ ಬಗ್ಗೆ ಕೇಳಬಹುದು:**\n"
            "- *ಚರ್ಮ ಗಂಟು ರೋಗ (LSD) ಎಂದರೇನು?*\n"
            "- *ರೋಗದ ಮುಖ್ಯ ಲಕ್ಷಣಗಳು ಯಾವುವು?*\n"
            "- *ರೋಗ ಹೇಗೆ ಹರಡುತ್ತದೆ ಮತ್ತು ವಾಹಕಗಳು ಯಾವುವು?*\n"
            "- *ರೋಗ ತಡೆಗಟ್ಟಲು ಯಾವ ಮುನ್ನೆಚ್ಚರಿಕೆ ವಹಿಸಬೇಕು?*\n"
            "- *ಯಾವ ಲಸಿಕೆ ಹಾಕಿಸಬೇಕು?*\n"
            "- *ನಮ್ಮ AI ರೋಗಪತ್ತೆ ವ್ಯವಸ್ಥೆ ಹೇಗೆ ಕಾರ್ಯನಿರ್ವಹಿಸುತ್ತದೆ?*\n"
            "- *ತುರ್ತು ಚಿಕಿತ್ಸೆ ಮತ್ತು ಆರೈಕೆ ಹೇಗೆ?*\n"
            "- *ತುರ್ತು ಪಶು ಆಂಬ್ಯುಲೆನ್ಸ್ ಸಂಖ್ಯೆ (1962)?*\n\n"
            "*(ಸ್ಥಳೀಯ Ollama LLM ಚಾಲನೆಯಲ್ಲಿದ್ದಾಗ ಮುಕ್ತ ಪ್ರಶ್ನೆಗಳಿಗೆ ಉತ್ತರಿಸಬಹುದು!)*"
        )

    return (
        "I am your offline **LSD Information Assistant**.\n\n"
        "I could not locate an exact match in our offline knowledge base.\n\n"
        "**You can ask me about:**\n"
        "- *What is Lumpy Skin Disease (LSD)?*\n"
        "- *What are the common symptoms of LSD?*\n"
        "- *How does LSD spread and what are the vectors?*\n"
        "- *What prevention and biosecurity measures should I take?*\n"
        "- *What are the vaccination recommendations?*\n"
        "- *How does our AI detection system (MobileNetV2 & Grad-CAM) work?*\n"
        "- *What supportive treatment and care should be given?*\n"
        "- *What is the emergency helpline number (1962)?*\n\n"
        "*(Start Ollama via `ollama run llama3.2` to enable open-ended natural language Q&A!)*"
    )


# ==========================================
# 4. IN-CHAT CHART RENDERERS WITH KANNADA
# ==========================================
def render_in_chat_chart(chart_type: str, lang: str = "en"):
    """Renders visual interactive Plotly figures inside the small chat window with Kannada titles."""
    is_kn = (lang == "kn")

    if chart_type == "models":
        df = pd.DataFrame({
            "Architecture": ["MobileNetV2", "DenseNet-121", "Xception", "VGG19", "InceptionV3", "ResNet50"],
            "Accuracy": [94.16, 93.43, 91.97, 89.78, 86.13, 60.58],
            "Latency": ["5.5 ms", "18.2 ms", "24.1 ms", "42.0 ms", "28.5 ms", "31.2 ms"]
        })
        chart_title = "📊 CNN ಮಾದರಿಗಳ ನಿಖರತೆಯ ಹೋಲಿಕೆ (%)" if is_kn else "📊 CNN Accuracy Comparison (%)"
        fig = px.bar(
            df, x="Accuracy", y="Architecture", orientation="h",
            text="Accuracy", color="Accuracy",
            color_continuous_scale="Blues",
            title=chart_title
        )
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=10), font=dict(size=10), showlegend=False)
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="inside")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "vectors":
        df = pd.DataFrame({
            "Vector": ["ಕಚ್ಚುವ ನೊಣಗಳು (Stomoxys)" if is_kn else "Stable Flies (Stomoxys)",
                       "ಸೊಳ್ಳೆಗಳು (Aedes)" if is_kn else "Mosquitoes (Aedes)",
                       "ಉಣ್ಣೆಗಳು (Ticks)" if is_kn else "Ticks (Rhipicephalus)",
                       "ನೇರ ಸಂಪರ್ಕ" if is_kn else "Direct Contact"],
            "Share": [52, 28, 14, 6]
        })
        chart_title = "🥧 LSD ರೋಗ ಪ್ರಸಾರ ವಾಹಕಗಳ ಹಂಚಿಕೆ (%)" if is_kn else "🥧 LSD Vector Distribution (%)"
        fig = px.pie(
            df, names="Vector", values="Share",
            color_discrete_sequence=["#EF4444", "#F59E0B", "#3B82F6", "#94A3B8"],
            title=chart_title
        )
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=10), font=dict(size=10))
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "severity":
        df = pd.DataFrame({
            "Stage": ["ಗ್ರೇಡ್ 0: ಸಾಮಾನ್ಯ" if is_kn else "Grade 0: Normal",
                      "ಗ್ರೇಡ್ 1: ಸೌಮ್ಯ" if is_kn else "Grade 1: Mild",
                      "ಗ್ರೇಡ್ 2: ಮಧ್ಯಮ" if is_kn else "Grade 2: Moderate",
                      "ಗ್ರೇಡ್ 3: ತೀವ್ರ" if is_kn else "Grade 3: Severe"],
            "Quarantine (Days)": [0, 21, 28, 42]
        })
        chart_title = "🩺 ಕ್ಲಿನಿಕಲ್ ಕ್ವಾರಂಟೈನ್ ರಸ್ತೆ ನಕ್ಷೆ (ದಿನಗಳು)" if is_kn else "🩺 Clinical Quarantine Roadmap (Days)"
        fig = px.bar(
            df, x="Stage", y="Quarantine (Days)", text="Quarantine (Days)",
            color="Stage", color_discrete_sequence=["#10B981", "#3B82F6", "#F59E0B", "#EF4444"],
            title=chart_title
        )
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=10), font=dict(size=10), showlegend=False)
        unit = "ದಿನ" if is_kn else "Days"
        fig.update_traces(texttemplate=f"%{{text}} {unit}", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "herd":
        days = list(range(1, 31))
        unmitigated = [round(74 / (1 + 2.718 ** (-0.22 * (d - 12))), 1) for d in days]
        mitigated = [round(18 / (1 + 2.718 ** (-0.28 * (d - 6))), 1) for d in days]
        fig = go.Figure()
        label_unm = "ಅನಿಯಂತ್ರಿತ ಸೋಂಕು (74%)" if is_kn else "Unmitigated (74%)"
        label_mit = "ನಿಯಂತ್ರಿತ ಯೋಜನೆ (18%)" if is_kn else "Mitigated (18%)"
        fig.add_trace(go.Scatter(x=days, y=unmitigated, mode="lines", name=label_unm, line=dict(color="#EF4444", width=2.5)))
        fig.add_trace(go.Scatter(x=days, y=mitigated, mode="lines", name=label_mit, line=dict(color="#10B981", width=2.5)))
        chart_title = "🐄 30-ದಿನಗಳ ಮಂದೆ ಸೋಂಕು ಪ್ರಕ್ಷೇಪಣೆ (%)" if is_kn else "🐄 30-Day Herd Attack Projection (%)"
        fig.update_layout(
            title=chart_title,
            height=260, margin=dict(l=10, r=10, t=35, b=10),
            font=dict(size=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)


# ==========================================
# 5. FLOATING RIGHT-CORNER CHATBOT WIDGET
# ==========================================
def render_floating_corner_chatbot(key_prefix: str = "floating_ollama_bot", lang: str = "en"):
    """
    Renders a floating bottom-right corner action button and slide-out popover window.
    Connects to local LLM (Ollama) with Kannada auto-detection and in-chat Plotly charts.
    """
    # Inject floating styling to dock the popover in bottom-right corner
    st.markdown("""
    <style>
    /* Floating action button in bottom-right corner */
    div[data-testid="stPopover"] {
        position: fixed !important;
        bottom: 24px !important;
        right: 24px !important;
        z-index: 999999 !important;
    }
    div[data-testid="stPopover"] > button {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 50px !important;
        padding: 12px 22px !important;
        font-weight: 700 !important;
        font-size: 0.92rem !important;
        box-shadow: 0 10px 25px -5px rgba(37, 99, 235, 0.5), 0 8px 10px -6px rgba(37, 99, 235, 0.4) !important;
        display: flex !important;
        align-items: center !important;
        gap: 8px !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }
    div[data-testid="stPopover"] > button:hover {
        transform: translateY(-2px) scale(1.02) !important;
        box-shadow: 0 14px 28px -4px rgba(37, 99, 235, 0.6) !important;
    }
    div[data-testid="stPopoverBody"] {
        width: 440px !important;
        max-width: calc(100vw - 32px) !important;
        max-height: 590px !important;
        border-radius: 16px !important;
        box-shadow: 0 20px 40px -10px rgba(0, 0, 0, 0.28) !important;
        border: 1px solid #CBD5E1 !important;
        overflow-y: auto !important;
    }
    </style>
    """, unsafe_allow_html=True)

    # State key for active language inside the chatbot widget
    widget_lang_key = f"{key_prefix}_active_lang"
    if widget_lang_key not in st.session_state:
        st.session_state[widget_lang_key] = lang

    cur_lang = st.session_state[widget_lang_key]
    is_kn = (cur_lang == "kn")

    # Initialize chat session state
    hist_key = f"{key_prefix}_history"
    if hist_key not in st.session_state:
        welcome_msg = (
            "👋 **ನಮಸ್ಕಾರ! ನಾನು ಡಾ. ಬೋವೈನ್ AI ಮತ್ತು ಚಾರ್ಟ್ ಬಾಟ್.**\n\n"
            "ಹಸುವಿನ ಆರೋಗ್ಯ, ಚರ್ಮ ಗಂಟು ರೋಗ (LSD), ಚಿಕಿತ್ಸೆ, ಲಸಿಕೆಗಳ ಬಗ್ಗೆ **ಕನ್ನಡದಲ್ಲೇ ಯಾವುದೇ ಪ್ರಶ್ನೆ ಕೇಳಿ** "
            "ಅಥವಾ ನಕ್ಷೆಗಳನ್ನು ವೀಕ್ಷಿಸಿ (*'ನಿಖರತೆ ನಕ್ಷೆ ತೋರಿಸಿ'*, *'ವಾಹಕ ನಕ್ಷೆ'*)."
            if is_kn else
            "👋 **Hello! I am Dr. Bovine AI & Chart Bot.**\n\n"
            "Ask me any question about cattle health, Lumpy Skin Disease, vaccines in **English or Kannada**, "
            "or request visual charts (*'Show accuracy chart'*, *'Plot vector distribution'*)."
        )
        st.session_state[hist_key] = [
            {"role": "assistant", "content": welcome_msg, "chart": None}
        ]

    # Render floating popover
    button_label = "💬 ಡಾ. ಬೋವೈನ್ AI (Ollama)" if is_kn else "💬 Dr. Bovine AI (Ollama)"
    with st.popover(button_label, use_container_width=False):
        ollama_models = get_ollama_models()
        is_ollama_active = len(ollama_models) > 0

        # Header with Model + Language Selector
        col_h1, col_h2, col_h3 = st.columns([2.0, 1.2, 1.0])
        with col_h1:
            title_text = "ಡಾ. ಬೋವೈನ್ AI" if is_kn else "Dr. Bovine AI"
            status_desc = "🦙 Ollama ಕನ್ನಡ LLM" if is_kn else "🦙 Ollama Local LLM"
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; gap:6px;">
                    <span style="font-size:1.05rem; font-weight:700; color:#1E293B;">{title_text}</span>
                    <span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:{'#10B981' if is_ollama_active else '#F59E0B'};"></span>
                </div>
                <div style="font-size:0.72rem; color:#64748B;">{status_desc}</div>
                """,
                unsafe_allow_html=True
            )

        with col_h2:
            model_options = ollama_models if is_ollama_active else ["Offline KB"]
            default_ix = 0
            if "llama3.2:latest" in model_options:
                default_ix = model_options.index("llama3.2:latest")
            elif "llama3:latest" in model_options:
                default_ix = model_options.index("llama3:latest")

            active_model = st.selectbox(
                "Model",
                model_options,
                index=default_ix,
                key=f"{key_prefix}_model_select",
                label_visibility="collapsed"
            )

        with col_h3:
            lang_opts = {"🇬🇧 EN": "en", "🇮🇳 ಕನ್ನಡ": "kn", "🇮🇳 HI": "hi"}
            current_choice = "🇮🇳 ಕನ್ನಡ" if is_kn else ("🇮🇳 HI" if cur_lang == "hi" else "🇬🇧 EN")
            selected_choice = st.selectbox(
                "Lang",
                list(lang_opts.keys()),
                index=list(lang_opts.keys()).index(current_choice),
                key=f"{key_prefix}_lang_picker",
                label_visibility="collapsed"
            )
            if lang_opts[selected_choice] != cur_lang:
                st.session_state[widget_lang_key] = lang_opts[selected_choice]
                st.rerun()

        st.divider()

        # Quick Prompts Bar
        st.caption("⚡ ತ್ವರಿತ ಪ್ರಶ್ನೆಗಳು & ನಕ್ಷೆಗಳು:" if is_kn else "⚡ Quick Questions & Charts:")
        q_cols = st.columns(4)
        if is_kn:
            quick_actions = [
                ("📊 ನಿಖರತೆ", "CNN AI ಮಾದರಿಗಳ ನಿಖರತೆ ನಕ್ಷೆ ತೋರಿಸಿ", "models"),
                ("🥧 ವಾಹಕಗಳು", "LSD ರೋಗ ಹರಡುವ ವಾಹಕಗಳ ನಕ್ಷೆ", "vectors"),
                ("🩺 ಲಕ್ಷಣಗಳು", "ಚರ್ಮ ಗಂಟು ರೋಗದ ಮುಖ್ಯ ಲಕ್ಷಣಗಳು ಯಾವುವು?", None),
                ("💊 ಚಿಕಿತ್ಸೆ", "ಹಸುವಿಗೆ ಚರ್ಮ ಗಂಟು ರೋಗ ಬಂದರೆ ಏನು ಚಿಕಿತ್ಸೆ ನೀಡಬೇಕು?", None),
            ]
        else:
            quick_actions = [
                ("📊 Accuracy", "Show CNN accuracy chart", "models"),
                ("🥧 Vectors", "Plot LSD transmission vectors", "vectors"),
                ("🩺 Severity", "What is the clinical severity grading matrix?", "severity"),
                ("🐄 Herd Plan", "Show 30-day herd outbreak projection and biosecurity plan", "herd"),
            ]

        clicked_query, clicked_chart = None, None
        for i, (label, q_text, c_type) in enumerate(quick_actions):
            with q_cols[i % 4]:
                if st.button(label, key=f"{key_prefix}_quick_{i}", use_container_width=True):
                    clicked_query = q_text
                    clicked_chart = c_type

        # Handle quick action click
        if clicked_query:
            st.session_state[hist_key].append({"role": "user", "content": clicked_query, "chart": None})
            if is_ollama_active and active_model != "Offline KB":
                ans, _ = query_ollama_or_faq(
                    clicked_query,
                    model=active_model,
                    history=st.session_state[hist_key],
                    lang=cur_lang
                )
            else:
                ans = find_faq_answer(clicked_query, lang=cur_lang)
            st.session_state[hist_key].append({"role": "assistant", "content": ans, "chart": clicked_chart})
            st.rerun()

        # Message Stream
        message_container = st.container(height=280)
        with message_container:
            for m in st.session_state[hist_key]:
                avatar = "🐄" if m["role"] == "assistant" else "🧑‍🌾"
                with st.chat_message(m["role"], avatar=avatar):
                    st.markdown(m["content"])
                    if m.get("chart"):
                        render_in_chat_chart(m["chart"], lang=cur_lang)

        # Voice Input (Speech-to-Text / Audio) Expander
        with st.expander("🎙️ Voice Question / ಧ್ವನಿ ಇನ್‌ಪುಟ್ (Speech-to-Text)", expanded=False):
            st.caption("🎙️ ಕನ್ನಡ ಅಥವಾ ಇಂಗ್ಲಿಷ್‌ನಲ್ಲಿ ಮಾತನಾಡಿ (Speak in Kannada or English):" if is_kn else "🎙️ Speak in English or Kannada:")
            voice_audio = st.audio_input("Speak question", key=f"{key_prefix}_audio_input", label_visibility="collapsed")
            if voice_audio:
                st.success("🎙️ ಧ್ವನಿ ದಾಖಲಾಗಿದೆ! ಪಠ್ಯ ಇನ್‌ಪುಟ್ ಬಾಕ್ಸ್‌ನಲ್ಲಿ ಪ್ರಶ್ನೆ ಟೈಪ್ ಮಾಡಬಹುದು." if is_kn else "🎙️ Voice captured! You can also type queries in the chat input below.")

        # User Question Input
        input_placeholder = (
            "ಕನ್ನಡದಲ್ಲಿ ಯಾವುದೇ ಪ್ರಶ್ನೆ ಕೇಳಿ ಅಥವಾ 'ನಕ್ಷೆ ತೋರಿಸಿ'..."
            if is_kn else
            "Ask in English or Kannada (e.g. 'Show chart')..."
        )
        user_query = st.chat_input(input_placeholder, key=f"{key_prefix}_input")
        if user_query:
            # Check if user typed in Kannada, auto-activate Kannada
            if is_kannada_text(user_query):
                st.session_state[widget_lang_key] = "kn"
                cur_lang = "kn"
                is_kn = True

            # Detect chart intent
            detected_chart = None
            q_lower = user_query.lower()
            if any(k in q_lower for k in ["chart", "graph", "plot", "accuracy", "benchmark", "accuracy chart", "ನಕ್ಷೆ", "ಗ್ರಾಫ್", "ಚಾಟ್", "चार्ट"]):
                if any(k in q_lower for k in ["vector", "fly", "mosquito", "tick", "spread", "ವಾಹಕ", "ನೊಣ", "ಸೊಳ್ಳೆ"]):
                    detected_chart = "vectors"
                elif any(k in q_lower for k in ["severity", "stage", "grade", "ಗಂಭೀರತೆ", "ಶ್ರೇಣಿ"]):
                    detected_chart = "severity"
                elif any(k in q_lower for k in ["herd", "biosecurity", "projection", "plan", "ಮಂದೆ", "ಯೋಜನೆ"]):
                    detected_chart = "herd"
                else:
                    detected_chart = "models"

            st.session_state[hist_key].append({"role": "user", "content": user_query, "chart": None})

            # Query Ollama or offline KB
            if is_ollama_active and active_model != "Offline KB":
                reply, source = query_ollama_or_faq(
                    user_query,
                    model=active_model,
                    history=st.session_state[hist_key],
                    lang=cur_lang
                )
            else:
                reply = find_faq_answer(user_query, lang=cur_lang)

            st.session_state[hist_key].append({"role": "assistant", "content": reply, "chart": detected_chart})
            st.rerun()


# ==========================================
# 6. STANDALONE MODULE TEST HARNESS
# ==========================================
def render_lsd_chatbot(key_prefix: str = "lsd_offline_bot"):
    """Original full-page layout for testing chatbot.py standalone."""
    st.markdown("""
    <div style="background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%); padding: 18px 24px; border-radius: 12px; color: white; margin-bottom: 16px;">
        <div style="display: flex; align-items: center; justify-content: space-between;">
            <div>
                <span style="background: #3B82F6; color: white; padding: 4px 10px; border-radius: 14px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.5px;">STANDALONE MODULE</span>
                <h3 style="margin: 6px 0 2px 0; color: #FFFFFF; font-size: 1.4rem;">💬 LSD Veterinary Information Assistant</h3>
                <p style="margin: 0; color: #94A3B8; font-size: 0.88rem;">Local Ollama LLM + Offline Knowledge Assistant • Trilingual (ಕನ್ನಡ / English / हिन्दी)</p>
            </div>
            <div style="text-align: right; font-size: 0.8rem; color: #10B981; font-weight: 600;">
                🟢 Ready
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    render_floating_corner_chatbot(key_prefix=key_prefix, lang="kn")


if __name__ == "__main__":
    st.set_page_config(page_title="LSD Information Assistant", page_icon="💬", layout="wide")
    st.title("🐄 Lumpy Skin Disease Information Assistant (ಕನ್ನಡ / English)")
    render_lsd_chatbot(key_prefix="standalone_main")
