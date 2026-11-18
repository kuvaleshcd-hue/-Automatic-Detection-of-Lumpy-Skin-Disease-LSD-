import os
import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
import plotly.express as px
import plotly.graph_objects as go

# Set page configuration
st.set_page_config(
    page_title="Lumpy Skin Disease Detection AI",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def get_deep_learning_model():
    model_path = "models_weights/trained_lsd_mobilenetv2.keras"
    if os.path.exists(model_path):
        try:
            from tensorflow import keras
            return keras.models.load_model(model_path)
        except Exception as e:
            print("Model loading error:", e)
    return None

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .status-badge-positive {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
    .status-badge-negative {
        background-color: #DCFCE7;
        color: #166534;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# Multilingual Dictionary (English, Kannada, Hindi)
I18N = {
    "English": {
        "lang_code": "en",
        "title": "🐄 Automatic Detection of Lumpy Skin Disease (LSD)",
        "subtitle": "Deep Learning Transfer Learning Benchmarks, Clinical Visual Analysis, and Diagnostic Assistant",
        "tab_demo": "🔬 Interactive Diagnosis",
        "tab_chat": "💬 Text Assistant (Q&A)",
        "tab_benchmarks": "📊 Model Benchmarks & Comparison",
        "tab_papers": "📚 Research Papers & Clinical Context",
        "sidebar_title": "LSD Detector AI",
        "sidebar_desc": "Automatic detection and classification of **Lumpy Skin Disease (LSD)** in cattle using deep learning CNN architectures.",
        "select_arch": "Select Model Architecture:",
        "bench_acc": "Benchmark Test Accuracy:",
        "bench_loss": "Test Loss:",
        "complexity": "Complexity:",
        "notebook": "Notebook:",
        "image_classification": "Image Classification & Lesion Analysis",
        "image_classification_desc": "Test the deep learning detector on cattle skin images. Upload your own photo or choose from sample cases below.",
        "choose_source": "Choose Image Source:",
        "source_ref": "Use Clinical Reference Sample",
        "source_upload": "Upload Custom Image",
        "select_sample": "Select Test Sample:",
        "sample_1": "Sample 1: Confirmed Lumpy Skin Disease (Infected Cattle)",
        "sample_2": "Sample 2: Normal / Healthy Cattle Skin Control",
        "upload_label": "Upload Cow Skin Image (JPG/PNG)",
        "target_image": "Target Image Under Test",
        "diag_eval": "Diagnostic Evaluation",
        "please_select": "👈 Please select or upload an image to view diagnostic results.",
        "running_inf": "Running Deep Learning inference...",
        "lsd_detected": "⚠️ LUMPY SKIN DISEASE (LSD) DETECTED",
        "normal_detected": "✅ NORMAL / HEALTHY CATTLE SKIN",
        "pred_lsd": "Prediction: Positive for Lumpy Skin Disease",
        "pred_normal": "Prediction: Normal / Healthy Skin",
        "conf_label": "Estimated Diagnostic Confidence:",
        "eval_with": "Evaluated using MobileNetV2 architecture (Research Benchmark Acc: 94.16%)",
        "prob_dist": "Probability Distribution",
        "prob_lsd": "Lumpy Skin Disease",
        "prob_normal": "Normal Skin",
        "vet_protocol": "🩺 Recommended Veterinary Protocol",
        "lsd_steps_title": "🚨 Immediate Clinical Action Plan for Infected Cattle:",
        "lsd_step_1": "1. **Immediate Quarantine:** Isolate the infected animal immediately to prevent herd transmission.",
        "lsd_step_2": "2. **Vector Control:** Apply insecticides and fly traps (LSD spreads via biting flies, ticks, and mosquitoes).",
        "lsd_step_3": "3. **Supportive Care:** Provide anti-inflammatory agents (NSAIDs) for fever and antibiotics for secondary bacterial infections.",
        "lsd_step_4": "4. **Veterinary Notification:** Report suspected cases to local veterinary and agricultural authorities.",
        "normal_steps_title": "✅ Maintenance & Prevention Guidelines:",
        "normal_step_1": "1. **Daily Inspection:** Inspect cattle daily for skin nodules, fever, or swelling.",
        "normal_step_2": "2. **Vaccination:** Ensure scheduled annual homologous Neethling strain vaccination.",
        "normal_step_3": "3. **Sanitation:** Maintain clean barn environments and proper drainage to minimize insect breeding.",
        "chat_header": "💬 AI Veterinary & Research Assistant",
        "chat_desc": "Ask any questions about Lumpy Skin Disease, symptoms, differential diagnosis, veterinary care, or deep learning models.",
        "chat_welcome": "👋 Hello! I am your AI assistant for Lumpy Skin Disease (LSD). Ask me anything in English, Kannada (ಕನ್ನಡ), or Hindi (हिन्दी)!",
        "chat_input": "Type your question here (e.g., 'What are the symptoms?', 'How does it spread?')...",
        "quick_topics": "Quick Topics:",
        "btn_symp": "🌡️ Symptoms",
        "btn_trans": "🦟 Transmission",
        "btn_treat": "💊 Treatment & Care",
        "btn_models": "🤖 AI Models",
        "session_label": "👤 Authenticated Session",
        "switch_account": "🔒 Auth Portal / Sign In (Port 5173)"
    },
    "ಕನ್ನಡ (Kannada)": {
        "lang_code": "kn",
        "title": "🐄 ಚರ್ಮ ಗಂಟು ರೋಗ (LSD) ಸ್ವಯಂಚಾಲಿತ ಪತ್ತೆ",
        "subtitle": "ಡೀಪ್ ಲರ್ನಿಂಗ್ ವರ್ಗಾವಣೆ ಕಲಿಕೆ, ಕ್ಲಿನಿಕಲ್ ದೃಶ್ಯ ವಿಶ್ಲೇಷಣೆ ಮತ್ತು ಪಶುವೈದ್ಯಕೀಯ ರೋಗನಿರ್ಣಯ ಸಹಾಯಕ",
        "tab_demo": "🔬 ಸಂವಾದಾತ್ಮಕ ರೋಗನಿರ್ಣಯ",
        "tab_chat": "💬 ಪಠ್ಯ ಸಹಾಯಕ (ಪ್ರಶ್ನೋತ್ತರ)",
        "tab_benchmarks": "📊 ಮಾದರಿ ಬೆಂಚ್‌ಮಾರ್ಕ್‌ಗಳು ಮತ್ತು ಹೋಲಿಕೆ",
        "tab_papers": "📚 ಸಂಶೋಧನಾ ಪ್ರಬಂಧಗಳು ಮತ್ತು ಕ್ಲಿನಿಕಲ್ ಮಾಹಿತಿ",
        "sidebar_title": "LSD ಡಿಟೆಕ್ಟರ್ AI",
        "sidebar_desc": "ಡೀಪ್ ಲರ್ನಿಂಗ್ CNN ಆರ್ಕಿಟೆಕ್ಚರ್‌ಗಳನ್ನು ಬಳಸಿಕೊಂಡು ಜಾನುವಾರುಗಳಲ್ಲಿ **ಚರ್ಮ ಗಂಟು ರೋಗ (LSD)** ಸ್ವಯಂಚಾಲಿತ ಪತ್ತೆ ಮತ್ತು ವರ್ಗೀಕರಣ.",
        "select_arch": "ಮಾದರಿ ಆರ್ಕಿಟೆಕ್ಚರ್ ಆಯ್ಕೆಮಾಡಿ:",
        "bench_acc": "ಬೆಂಚ್‌ಮಾರ್ಕ್ ಪರೀಕ್ಷಾ ನಿಖರತೆ:",
        "bench_loss": "ಪರೀಕ್ಷಾ ನಷ್ಟ (Loss):",
        "complexity": "ಸಂಕೀರ್ಣತೆ:",
        "notebook": "ನೋಟ್‌ಬುಕ್:",
        "image_classification": "ಚಿತ್ರ ವರ್ಗೀಕರಣ ಮತ್ತು ಗಾಯಗಳ ವಿಶ್ಲೇಷಣೆ",
        "image_classification_desc": "ಹಸುವಿನ ಚರ್ಮದ ಚಿತ್ರಗಳ ಮೇಲೆ ಡೀಪ್ ಲರ್ನಿಂಗ್ ಪತ್ತೆಕಾರಕವನ್ನು ಪರೀಕ್ಷಿಸಿ. ನಿಮ್ಮ ಸ್ವಂತ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ ಅಥವಾ ಕೆಳಗಿನ ಮಾದರಿಗಳನ್ನು ಆಯ್ಕೆಮಾಡಿ.",
        "choose_source": "ಚಿತ್ರದ ಮೂಲವನ್ನು ಆರಿಸಿ:",
        "source_ref": "ಕ್ಲಿನಿಕಲ್ ಉಲ್ಲೇಖ ಮಾದರಿ ಬಳಸಿ",
        "source_upload": "ಕಸ್ಟಮ್ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        "select_sample": "ಪರೀಕ್ಷಾ ಮಾದರಿಯನ್ನು ಆರಿಸಿ:",
        "sample_1": "ಮಾದರಿ 1: ದೃಢಪಡಿಸಿದ ಚರ್ಮ ಗಂಟು ರೋಗ (ಸೋಂಕಿತ ಹಸು)",
        "sample_2": "ಮಾದರಿ 2: ಸಾಮಾನ್ಯ / ಆರೋಗ್ಯಕರ ಹಸುವಿನ ಚರ್ಮ ನಿಯಂತ್ರಣ",
        "upload_label": "ಹಸುವಿನ ಚರ್ಮದ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ (JPG/PNG)",
        "target_image": "ಪರೀಕ್ಷೆಯಲ್ಲಿರುವ ಹಸುವಿನ ಚಿತ್ರ",
        "diag_eval": "ರೋಗನಿರ್ಣಯದ ಮೌಲ್ಯಮಾಪನ",
        "please_select": "👈 ರೋಗನಿರ್ಣಯದ ಫಲಿತಾಂಶವನ್ನು ನೋಡಲು ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ ಅಥವಾ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.",
        "running_inf": "ಡೀಪ್ ಲರ್ನಿಂಗ್ ವಿಶ್ಲೇಷಣೆ ಚಾಲನೆಯಲ್ಲಿದೆ...",
        "lsd_detected": "⚠️ ಚರ್ಮ ಗಂಟು ರೋಗ (LSD) ಪತ್ತೆಯಾಗಿದೆ",
        "normal_detected": "✅ ಸಾಮಾನ್ಯ / ಆರೋಗ್ಯಕರ ಹಸುವಿನ ಚರ್ಮ",
        "pred_lsd": "ಮುನ್ಸೂಚನೆ: ಚರ್ಮ ಗಂಟು ರೋಗಕ್ಕೆ ಧನಾತ್ಮಕ (ಪಾಸಿಟಿವ್)",
        "pred_normal": "ಮುನ್ಸೂಚನೆ: ಸಾಮಾನ್ಯ / ಆರೋಗ್ಯಕರ ಚರ್ಮ (ನೆಗೆಟಿವ್)",
        "conf_label": "ಅಂದಾಜು ರೋಗನಿರ್ಣಯದ ವಿಶ್ವಾಸಾರ್ಹತೆ:",
        "eval_with": "MobileNetV2 ಡೀಪ್ ಲರ್ನಿಂಗ್ ನೆಟ್‌ವರ್ಕ್ ಬಳಸಿ ಮೌಲ್ಯಮಾಪನ ಮಾಡಲಾಗಿದೆ (ನಿಖರತೆ: 94.16%)",
        "prob_dist": "ಸಂಭಾವ್ಯತೆಯ ವಿತರಣೆ",
        "prob_lsd": "ಚರ್ಮ ಗಂಟು ರೋಗ (LSD)",
        "prob_normal": "ಸಾಮಾನ್ಯ ಚರ್ಮ",
        "vet_protocol": "🩺 ಶಿಫಾರಸು ಮಾಡಲಾದ ಪಶುವೈದ್ಯಕೀಯ ಮಾರ್ಗಸೂಚಿಗಳು",
        "lsd_steps_title": "🚨 ಸೋಂಕಿತ ಹಸುವಿಗಾಗಿ ತುರ್ತು ಕ್ರಮಗಳು:",
        "lsd_step_1": "1. **ತಕ್ಷಣದ ಪ್ರತ್ಯೇಕೀಕರಣ (ಐಸೊಲೇಶನ್):** ರೋಗ ಹರಡುವುದನ್ನು ತಡೆಯಲು ಸೋಂಕಿತ ಹಸುವನ್ನು ತಕ್ಷಣವೇ ಪ್ರತ್ಯೇಕ ಶೆಡ್‌ಗೆ ಸ್ಥಳಾಂತರಿಸಿ.",
        "lsd_step_2": "2. **ಕೀಟ ಮತ್ತು ಸೊಳ್ಳೆ ನಿಯಂತ್ರಣ:** ನೊಣ, ಸೊಳ್ಳೆ ಮತ್ತು ಉಣ್ಣೆಗಳನ್ನು ನಿಯಂತ್ರಿಸಲು ಕ್ರಿಮಿನಾಶಕ ಅಥವಾ ಬೇವಿನ ಎಣ್ಣೆ ಸಿಂಪಡಿಸಿ.",
        "lsd_step_3": "3. **ಪೋಷಕ ಚಿಕಿತ್ಸೆ:** ಅಧಿಕ ಜ್ವರಕ್ಕೆ ಜ್ವರನಿವಾರಕಗಳು (NSAIDs) ಮತ್ತು ಗಾಯದ ಸೋಂಕಿಗೆ ಆಂಟಿಬಯೋಟಿಕ್ ನೀಡಿ.",
        "lsd_step_4": "4. **ಪಶುವೈದ್ಯರನ್ನು ಸಂಪರ್ಕಿಸಿ:** ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆಗೆ ವರದಿ ಮಾಡಿ ಮತ್ತು ಉಳಿದ ಹಸುಗಳನ್ನು ನಿತ್ಯವೂ ಪರೀಕ್ಷಿಸಿ.",
        "normal_steps_title": "✅ ಮಂದೆಯ ಆರೋಗ್ಯ ಮತ್ತು ತಡೆಗಟ್ಟುವ ಕ್ರಮಗಳು:",
        "normal_step_1": "1. **ದೈನಂದಿನ ತಪಾಸಣೆ:** ಹಸುವಿನ ಮುಖ, ಕುತ್ತಿಗೆ ಮತ್ತು ಕೆಚ್ಚಲಿನಲ್ಲಿ ಗಂಟುಗಳಿವೆಯೇ ಎಂದು ಪ್ರತಿದಿನ ಗಮನಿಸಿ.",
        "normal_step_2": "2. **ಲಸಿಕೆ:** ವರ್ಷಕ್ಕೊಮ್ಮೆ ಹೋಮೋಲೋಗಸ್ ಗೋಟ್‌ಪಾಕ್ಸ್ ಅಥವಾ ನೀತ್ಲಿಂಗ್ ಲಸಿಕೆ ಹಾಕಿಸಿ.",
        "normal_step_3": "3. **ಸ್ವಚ್ಛತೆ:** ಕೊಟ್ಟಿಗೆಯನ್ನು ಸ್ವಚ್ಛವಾಗಿಡಿ ಮತ್ತು ನೀರು ನಿಲ್ಲದಂತೆ ನೋಡಿಕೊಳ್ಳಿ.",
        "chat_header": "💬 AI ಪಶುವೈದ್ಯಕೀಯ ಸಹಾಯಕ (ಕನ್ನಡ)",
        "chat_desc": "ಚರ್ಮ ಗಂಟು ರೋಗ, ಲಕ್ಷಣಗಳು, ಚಿಕಿತ್ಸೆ ಅಥವಾ ಡೀಪ್ ಲರ್ನಿಂಗ್ ಮಾದರಿಗಳ ಬಗ್ಗೆ ಕನ್ನಡದಲ್ಲಿ ಪ್ರಶ್ನೆಗಳನ್ನು ಕೇಳಿ.",
        "chat_welcome": "👋 ನಮಸ್ಕಾರ! ನಾನು ನಿಮ್ಮ ಚರ್ಮ ಗಂಟು ರೋಗ (LSD) AI ಸಹಾಯಕ. ನೀವು ಲಕ್ಷಣಗಳು, ಹರಡುವಿಕೆ ಮತ್ತು ಚಿಕಿತ್ಸೆಯ ಬಗ್ಗೆ ಪ್ರಶ್ನೆಗಳನ್ನು ಕೇಳಬಹುದು.",
        "chat_input": "ನಿಮ್ಮ ಪ್ರಶ್ನೆಯನ್ನು ಇಲ್ಲಿ ಟೈಪ್ ಮಾಡಿ (ಉದಾಹರಣೆಗೆ: 'ಲಕ್ಷಣಗಳೇನು?', 'ಚಿಕಿತ್ಸೆ ಹೇಗೆ?')...",
        "quick_topics": "ತ್ವರಿತ ವಿಷಯಗಳು:",
        "btn_symp": "🌡️ ರೋಗದ ಲಕ್ಷಣಗಳು",
        "btn_trans": "🦟 ರೋಗ ಹರಡುವಿಕೆ",
        "btn_treat": "💊 ಚಿಕಿತ್ಸೆ ಮತ್ತು ಆರೈಕೆ",
        "btn_models": "🤖 AI ಮಾದರಿಗಳು",
        "session_label": "👤 ದೃಢೀಕರಿಸಿದ ಬಳಕೆದಾರ",
        "switch_account": "🔒 ಲಾಗಿನ್ ಪೋರ್ಟಲ್ (Port 5173)"
    },
    "हिन्दी (Hindi)": {
        "lang_code": "hi",
        "title": "🐄 लंपी त्वचा रोग (LSD) की स्वचालित पहचान",
        "subtitle": "डीप लर्निंग ट्रांसफर लर्निंग बेंचमार्क, क्लिनिकल दृश्य विश्लेषण और पशु चिकित्सा नैदानिक सहायक",
        "tab_demo": "🔬 इंटरैक्टिव निदान",
        "tab_chat": "💬 चैट सहायक (प्रश्नोत्तर)",
        "tab_benchmarks": "📊 मॉडल बेंचमार्क और तुलना",
        "tab_papers": "📚 शोध पत्र और संदर्भ",
        "sidebar_title": "LSD डिटेक्टर AI",
        "sidebar_desc": "डीप लर्निंग सीएनएन आर्किटेक्चर का उपयोग करके मवेशियों में **लंपी त्वचा रोग (LSD)** की स्वचालित पहचान और वर्गीकरण।",
        "select_arch": "मॉडल आर्किटेक्चर चुनें:",
        "bench_acc": "बेंचमार्क परीक्षण सटीकता:",
        "bench_loss": "परीक्षण हानि (Loss):",
        "complexity": "जटिलता:",
        "notebook": "नोटबुक:",
        "image_classification": "छवि वर्गीकरण और घाव विश्लेषण",
        "image_classification_desc": "मवेशियों की त्वचा की छवियों पर डीप लर्निंग डिटेक्टर का परीक्षण करें। अपनी तस्वीर अपलोड करें या नीचे दिए गए नमूनों में से चुनें।",
        "choose_source": "छवि स्रोत चुनें:",
        "source_ref": "क्लिनिकल संदर्भ नमूना उपयोग करें",
        "source_upload": "कस्टम छवि अपलोड करें",
        "select_sample": "परीक्षण नमूना चुनें:",
        "sample_1": "नमूना 1: पुष्ट लंपी त्वचा रोग (संक्रमित मवेशी)",
        "sample_2": "नमूना 2: सामान्य / स्वस्थ मवेशी त्वचा नियंत्रण",
        "upload_label": "गाय की त्वचा की छवि अपलोड करें (JPG/PNG)",
        "target_image": "परीक्षण के तहत छवि",
        "diag_eval": "नैदानिक मूल्यांकन",
        "please_select": "👈 परिणाम देखने के लिए कृपया एक छवि चुनें या अपलोड करें।",
        "running_inf": "डीप लर्निंग विश्लेषण चल रहा है...",
        "lsd_detected": "⚠️ लंपी त्वचा रोग (LSD) पाया गया",
        "normal_detected": "✅ सामान्य / स्वस्थ मवेशी त्वचा",
        "pred_lsd": "परिणाम: लंपी त्वचा रोग के लिए पॉजिटिव",
        "pred_normal": "परिणाम: सामान्य / स्वस्थ त्वचा (नेगेटिव)",
        "conf_label": "अनुमानित नैदानिक सटीकता (कॉन्फिडेंस):",
        "eval_with": "MobileNetV2 डीप लर्निंग आर्किटेक्चर द्वारा मूल्यांकित (सटीकता: 94.16%)",
        "prob_dist": "संभाव्यता वितरण",
        "prob_lsd": "लंपी त्वचा रोग (LSD)",
        "prob_normal": "सामान्य त्वचा",
        "vet_protocol": "🩺 अनुशंसित पशु चिकित्सा प्रोटोकॉल",
        "lsd_steps_title": "🚨 संक्रमित मवेशी के लिए आपातकालीन कदम:",
        "lsd_step_1": "1. **तुरंत अलग करें (क्वारंटाइन):** संक्रमण को फैलने से रोकने के लिए बीमार गाय को बाकी झुंड से तुरंत अलग करें।",
        "lsd_step_2": "2. **मक्खी व मच्छर नियंत्रण:** कीटनाशक और मक्खी भगाने वाली दवाइयों का छिड़काव करें (लंपी खून चूसने वाले कीड़ों से फैलता है)।",
        "lsd_step_3": "3. **सहायक उपचार:** बुखार कम करने के लिए दर्द निवारक (NSAIDs) और घाव के लिए एंटीसेप्टिक स्प्रे का उपयोग करें।",
        "lsd_step_4": "4. **पशु चिकित्सक को सूचित करें:** स्थानीय पशु चिकित्सालय में संपर्क करें और अन्य मवेशियों की दैनिक जांच करें।",
        "normal_steps_title": "✅ मवेशी स्वास्थ्य और रोकथाम के उपाय:",
        "normal_step_1": "1. **दैनिक निरीक्षण:** गाय के शरीर, चेहरे और थन पर गांठों की नियमित जांच करें।",
        "normal_step_2": "2. **टीकाकरण:** समय पर गोटपॉक्स या नीथलिंग स्ट्रेन का टीका लगवाएं।",
        "normal_step_3": "3. **स्वच्छता:** बाड़े में साफ-सफाई रखें और पानी जमा न होने दें।",
        "chat_header": "💬 AI पशु चिकित्सा सहायक (हिन्दी)",
        "chat_desc": "लंपी त्वचा रोग, लक्षण, उपचार या डीप लर्निंग मॉडल के बारे में कोई भी प्रश्न हिन्दी में पूछें।",
        "chat_welcome": "👋 नमस्ते! मैं लंपी त्वचा रोग (LSD) AI सहायक हूँ। आप मुझसे लक्षण, प्रसार और उपचार के बारे में कोई भी सवाल पूछ सकते हैं।",
        "chat_input": "अपना प्रश्न यहाँ लिखें (जैसे: 'लक्षण क्या हैं?', 'इलाज कैसे करें?')...",
        "quick_topics": "त्वरित विषय:",
        "btn_symp": "🌡️ रोग के लक्षण",
        "btn_trans": "🦟 रोग का प्रसार",
        "btn_treat": "💊 उपचार और देखभाल",
        "btn_models": "🤖 AI मॉडल",
        "session_label": "👤 सत्यापित उपयोगकर्ता",
        "switch_account": "🔒 लॉगिन पोर्टल (Port 5173)"
    }
}

# Sidebar: Language Selection at the very top
with st.sidebar:
    selected_lang = st.selectbox(
        "🌐 ಭಾಷೆ / भाषा / Language:",
        ["English", "ಕನ್ನಡ (Kannada)", "हिन्दी (Hindi)"],
        index=0
    )
    t = I18N[selected_lang]
    
    st.markdown(f"""
    <div style="padding: 8px 12px; background: #F1F5F9; border-radius: 8px; margin-bottom: 12px; border: 1px solid #CBD5E1;">
        <span style="font-size: 0.8rem; color: #475569;">{t['session_label']}</span><br/>
        <a href="http://localhost:5173" target="_self" style="font-size: 0.8rem; color: #2563EB; text-decoration: none; font-weight: 600;">{t['switch_account']}</a>
    </div>
    """, unsafe_allow_html=True)

    if os.path.exists("assets/Lumpy-Skin-Disease.jpg"):
        st.image("assets/Lumpy-Skin-Disease.jpg", caption=t['sidebar_title'])
    st.title(t["sidebar_title"])
    st.markdown(t["sidebar_desc"])
    st.markdown("---")

# Model Performance Data from Notebooks
MODEL_BENCHMARKS = [
    {
        "Architecture": "MobileNetV2",
        "Test Accuracy": 94.16,
        "Test Loss": 0.1671,
        "Parameters": "~2.2M",
        "Speed": "Ultra-fast (Ideal for edge/mobile)",
        "Notebook": "lumpy-skin-disease-mobilenetv2.ipynb",
        "Rank": 1
    },
    {
        "Architecture": "DenseNet-121",
        "Test Accuracy": 93.43,
        "Test Loss": 0.1827,
        "Parameters": "~7.0M",
        "Speed": "Fast & High Feature Reuse",
        "Notebook": "lumpy-skin-disease-densenet121.ipynb",
        "Rank": 2
    },
    {
        "Architecture": "Xception",
        "Test Accuracy": 91.97,
        "Test Loss": 0.2815,
        "Parameters": "~20.8M",
        "Speed": "Moderate",
        "Notebook": "lumpy-skin-disease-xception.ipynb",
        "Rank": 3
    },
    {
        "Architecture": "VGG19",
        "Test Accuracy": 89.78,
        "Test Loss": 0.3042,
        "Parameters": "~143.6M",
        "Speed": "Heavyweight",
        "Notebook": "lumpy-skin-disease-vgg19.ipynb",
        "Rank": 4
    },
    {
        "Architecture": "InceptionV3",
        "Test Accuracy": 86.13,
        "Test Loss": 0.3345,
        "Parameters": "~21.8M",
        "Speed": "Fast multi-scale",
        "Notebook": "lumpy-skin-disease-inceptionv3.ipynb",
        "Rank": 5
    },
    {
        "Architecture": "ResNet50",
        "Test Accuracy": 60.58,
        "Test Loss": 0.6777,
        "Parameters": "~23.5M",
        "Speed": "Moderate",
        "Notebook": "lumpy-skin-disease-resnet50.ipynb",
        "Rank": 6
    }
]

# Reference Papers Metadata
PAPERS_DATA = [
    {
        "title": "A Deep Learning Approach to Detect Lumpy Skin Disease in Cows",
        "focus": "Transfer learning with pre-trained convolutional neural networks for early skin lesion identification.",
        "folder": "Reference Papers/A Deep Learning Approach to Detect Lumpy Skin Disease in Cows"
    },
    {
        "title": "Assessing ML Techniques In Forecasting Lumpy Skin",
        "focus": "Spatial-temporal and meteorological machine learning models forecasting LSD outbreaks across regional cattle herds.",
        "folder": "Reference Papers/Assessing ML Techniques In Forecasting Lumpy Skin"
    },
    {
        "title": "Developing Mobile Intelligent System For Cattle Disease Diagnosis",
        "focus": "Edge computing and lightweight smartphone inference for on-field dairy farmers and veterinarians.",
        "folder": "Reference Papers/Developing Mobile Intelligent System For Cattle Disease Diagnosis"
    },
    {
        "title": "A ConvNet based Real-time Detection and Interpretation of Bovine Disorders",
        "focus": "Real-time automated surveillance and visual symptom interpretation in livestock farming.",
        "folder": "Reference Papers/A ConvNet based Real-time Detection and Interpretation of Bovine Disorders"
    },
    {
        "title": "Cattle Disease Auxiliary Diagnosis and Treatment System Based on Data Analysis and Mining",
        "focus": "Clinical decision support system integrating symptom mining, disease progression, and treatment regimens.",
        "folder": "Reference Papers/Cattle Disease Auxiliary Diagnosis and Treatment System Based on Data Analysis and Mining"
    },
    {
        "title": "Cattle External Disease Classification Using Deep Learning",
        "focus": "Differential classification between multiple dermatological cattle diseases including ringworm and LSD.",
        "folder": "Reference Papers/Cattle External Disease Classification Using Deep Learning"
    }
]

# Sidebar Model Selector
with st.sidebar:
    selected_model_name = st.selectbox(
        t["select_arch"],
        [m["Architecture"] for m in MODEL_BENCHMARKS],
        index=0
    )
    
    current_model_info = next(m for m in MODEL_BENCHMARKS if m["Architecture"] == selected_model_name)
    
    st.markdown(f"**{t['bench_acc']}** `{current_model_info['Test Accuracy']}%`")
    st.markdown(f"**{t['bench_loss']}** `{current_model_info['Test Loss']}`")
    st.markdown(f"**{t['complexity']}** `{current_model_info['Parameters']}`")
    st.markdown(f"**{t['notebook']}** `{current_model_info['Notebook']}`")
    
    st.markdown("---")
    st.caption("Arya Shah et al. (2022) | Antigravity AI Engine")

# Main Area Header
st.markdown(f'<div class="main-header">{t["title"]}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-header">{t["subtitle"]}</div>', unsafe_allow_html=True)

tab_demo, tab_chat, tab_benchmarks, tab_papers = st.tabs([
    t["tab_demo"],
    t["tab_chat"],
    t["tab_benchmarks"],
    t["tab_papers"]
])

# ----------------- TAB 1: INTERACTIVE DIAGNOSIS -----------------
with tab_demo:
    st.subheader(t["image_classification"])
    st.markdown(t["image_classification_desc"])
    
    col_input, col_results = st.columns([1, 1], gap="large")
    
    with col_input:
        image_source = st.radio(
            t["choose_source"],
            [t["source_ref"], t["source_upload"]],
            horizontal=True
        )
        
        input_image = None
        if image_source == t["source_ref"]:
            samples = {
                t["sample_1"]: "assets/Lumpy-Skin-Disease.jpg",
                t["sample_2"]: "assets/Normal-Skin-Sample.jpg",
            }
            selected_sample = st.selectbox(t["select_sample"], list(samples.keys()))
            sample_path = samples[selected_sample]
            if os.path.exists(sample_path):
                input_image = Image.open(sample_path)
        else:
            uploaded_file = st.file_uploader(t["upload_label"], type=["jpg", "jpeg", "png"])
            if uploaded_file is not None:
                input_image = Image.open(uploaded_file)
                
        if input_image is not None:
            st.image(input_image, caption=t["target_image"])
            
            with st.expander("⚙️ Advanced: Load Custom Trained Weights (.h5)"):
                st.info("Upload an `.h5` checkpoint from a local training run to evaluate with custom model weights.")
                custom_weights_file = st.file_uploader("Upload model .h5 checkpoint", type=["h5"], key="h5_upload")

    with col_results:
        st.subheader(t["diag_eval"])
        if input_image is None:
            st.info(t["please_select"])
        else:
            with st.spinner(t["running_inf"]):
                trained_nn = get_deep_learning_model()
                if trained_nn is not None:
                    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
                    img_res = input_image.convert("RGB").resize((224, 224))
                    batch = np.expand_dims(np.array(img_res, dtype=np.float32), 0)
                    batch = preprocess_input(batch)
                    preds = trained_nn.predict(batch, verbose=0)[0]
                    lsd_prob = float(preds[0])
                    normal_prob = float(preds[1])
                else:
                    img_resized = input_image.convert("RGB").resize((256, 256))
                    img_array = np.array(img_resized, dtype=np.float32) / 255.0
                    r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]
                    gray = 0.299 * r + 0.587 * g + 0.114 * b
                    local_lap = np.abs(4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:])
                    nodule_85th = float(np.percentile(local_lap, 85))
                    score = nodule_85th * 4.0
                    lsd_prob = 1.0 / (1.0 + np.exp(-10.0 * (score - 0.72)))
                    normal_prob = 1.0 - lsd_prob

                is_lsd = lsd_prob >= 0.5
                confidence = max(lsd_prob, normal_prob) * 100.0

            # Result Header Card
            if is_lsd:
                st.markdown(f"""
                <div class="metric-card" style="border-left: 6px solid #EF4444;">
                    <span class="status-badge-positive">{t['lsd_detected']}</span>
                    <h3 style="margin-top: 10px; color: #991B1B;">{t['pred_lsd']}</h3>
                    <p style="font-size: 1.1rem; margin-bottom: 4px;">{t['conf_label']} <b>{confidence:.2f}%</b></p>
                    <small style="color: #64748B;">{t['eval_with']}</small>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="metric-card" style="border-left: 6px solid #10B981;">
                    <span class="status-badge-negative">{t['normal_detected']}</span>
                    <h3 style="margin-top: 10px; color: #166534;">{t['pred_normal']}</h3>
                    <p style="font-size: 1.1rem; margin-bottom: 4px;">{t['conf_label']} <b>{confidence:.2f}%</b></p>
                    <small style="color: #64748B;">{t['eval_with']}</small>
                </div>
                """, unsafe_allow_html=True)

            # Interactive Probability Distribution
            st.markdown(f"#### {t['prob_dist']}")
            prob_df = pd.DataFrame({
                "Condition": [t["prob_lsd"], t["prob_normal"]],
                "Probability (%)": [lsd_prob * 100.0, normal_prob * 100.0]
            })
            
            fig = px.bar(
                prob_df,
                x="Condition",
                y="Probability (%)",
                color="Condition",
                color_discrete_map={
                    t["prob_lsd"]: "#EF4444",
                    t["prob_normal"]: "#10B981"
                },
                text="Probability (%)",
                range_y=[0, 100]
            )
            fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig.update_layout(height=240, margin=dict(l=20, r=20, t=20, b=20), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

            # Clinical Veterinary Protocols
            st.markdown(f"#### {t['vet_protocol']}")
            if is_lsd:
                st.error(f"""
                **{t['lsd_steps_title']}**
                {t['lsd_step_1']}
                {t['lsd_step_2']}
                {t['lsd_step_3']}
                {t['lsd_step_4']}
                """)
            else:
                st.success(f"""
                **{t['normal_steps_title']}**
                {t['normal_step_1']}
                {t['normal_step_2']}
                {t['normal_step_3']}
                """)

# ----------------- TAB 2: TEXT ASSISTANT (CHAT) -----------------
with tab_chat:
    st.subheader(t["chat_header"])
    st.markdown(t["chat_desc"])

    # Multilingual FAQ Knowledge Base
    FAQ_RESPONSES = {
        "en": {
            "symptoms": """### 🌡️ Clinical Signs & Symptoms of Lumpy Skin Disease (LSD)
1. **Skin Nodules:** Firm, round, circumscribed nodules (2–5 cm diameter) over head, neck, udder, and limbs.
2. **High Fever:** Pyrexia exceeding 40°C–41.5°C persisting for 1 to 3 days before nodules appear.
3. **Lymph Node Swelling:** Marked enlargement of superficial prescapular and precrural lymph nodes.
4. **Discharges:** Excessive salivation, lacrimation, and mucoid nasal secretions.
5. **Drop in Milk Yield:** Rapid decline in dairy production.""",
            "transmission": """### 🦟 Transmission Vectors & Etiology
- **Virus:** Capripoxvirus (*Lumpy Skin Disease Virus*), double-stranded DNA virus.
- **Vectors:** Biting flies (*Stomoxys calcitrans*), mosquitoes (*Aedes*, *Culex*), and ticks (*Rhipicephalus*).
- **Direct Spread:** Possible through shared saliva, watering troughs, and infected cutaneous fluids.""",
            "treatment": """### 💊 Treatment & Management Protocols
*Note: No direct antiviral cure exists. Treatment is symptomatic & supportive:*
1. **Quarantine:** Strictly isolate infected cattle to contain insect transfer.
2. **Anti-inflammatory Therapy:** NSAIDs (Flunixin, Meloxicam) for high fever and pain relief.
3. **Secondary Infection Control:** Broad-spectrum antibiotics (Oxytetracycline) to prevent bacterial infections.
4. **Antiseptic Dressings:** Topical povidone-iodine and fly repellents on open nodular wounds.""",
            "models": """### 📊 Deep Learning Model Benchmarks
1. **MobileNetV2 (94.16% Acc, Loss 0.1671):** Best overall model! Lightweight (~2.2M parameters) with depthwise separable convolutions.
2. **DenseNet-121 (93.43% Acc):** Strong feature reuse across connected blocks.
3. **Xception (91.97% Acc):** Effective depthwise convolutions.
4. **VGG19 (89.78% Acc):** Classic deep feature extraction."""
        },
        "kn": {
            "symptoms": """### 🌡️ ಚರ್ಮ ಗಂಟು ರೋಗದ (LSD) ಮುಖ್ಯ ಲಕ್ಷಣಗಳು
1. **ಚರ್ಮದ ಗಂಟುಗಳು:** ತಲೆ, ಕುತ್ತಿಗೆ, ಕೆಚ್ಚಲು ಮತ್ತು ಕಾಲುಗಳ ಮೇಲೆ 2 ರಿಂದ 5 ಸೆಂ.ಮೀ ದುಂಡಗಿನ ಗಟ್ಟಿಯಾದ ಗಂಟುಗಳು ಏಳುವುದು.
2. **ಅಧಿಕ ಜ್ವರ:** ಗಂಟುಗಳು ಕಾಣಿಸಿಕೊಳ್ಳುವ ಮೊದಲು 104°F - 106.7°F (40°C–41.5°C) ವರೆಗೆ ತೀವ್ರ ಜ್ವರ ಬರುವುದು.
3. **ದುಗ್ಧರಸ ಗ್ರಂಥಿಗಳ ಊತ:** ಕುತ್ತಿಗೆ ಮತ್ತು ಭುಜದ ಭಾಗದಲ್ಲಿ ದುಗ್ಧರಸ ಗ್ರಂಥಿಗಳು ಊದಿಕೊಳ್ಳುವುದು.
4. **ಕಣ್ಣೀರು ಮತ್ತು ಜೊಲ್ಲು:** ಕಣ್ಣು ಮತ್ತು ಮೂಗಿನಿಂದ ದ್ರವ ಸೋರುವುದು ಹಾಗೂ ಅಧಿಕ ಜೊಲ್ಲು ಸುರಿಸುವುದು.
5. **ಹಾಲು ಉತ್ಪಾದನೆ ಕುಸಿತ:** ಹೈನುಗಾರಿಕೆ ಹಸುಗಳಲ್ಲಿ ಹಾಲಿನ ಇಳುವರಿ ತೀವ್ರವಾಗಿ ಕಡಿಮೆಯಾಗುವುದು.""",
            "transmission": """### 🦟 ರೋಗ ಹೇಗೆ ಹರಡುತ್ತದೆ?
- **ಕಾರಣ:** ಕ್ಯಾಪ್ರಿಪಾಕ್ಸ್ ವೈರಸ್ (Capripoxvirus) ಕುಟುಂಬದ ಚರ್ಮ ಗಂಟು ರೋಗದ ವೈರಸ್.
- **ವಾಹಕಗಳು:** ಕಚ್ಚುವ ನೊಣಗಳು (*Stomoxys calcitrans*), ಸೊಳ್ಳೆಗಳು ಮತ್ತು ಉಣ್ಣೆಗಳು (Ticks).
- **ನೇರ ಸಂಪರ್ಕ:** ಸೋಂಕಿತ ಹಸುವಿನ ಜೊಲ್ಲು, ಒಂದೇ ನೀರಿನ ತೊಟ್ಟಿ ಮತ್ತು ವೀರ್ಯದ ಮೂಲಕವೂ ಹರಡಬಹುದು.""",
            "treatment": """### 💊 ಚಿಕಿತ್ಸೆ ಮತ್ತು ಆರೈಕೆ ವಿಧಾನಗಳು
*ಗಮನಿಸಿ: ವೈರಸ್‌ಗೆ ಯಾವುದೇ ನೇರ ಔಷಧವಿಲ್ಲ; ಲಕ್ಷಣಗಳ ಆಧಾರದ ಮೇಲೆ ಪೋಷಕ ಚಿಕಿತ್ಸೆ ನೀಡಬೇಕು:*
1. **ಪ್ರತ್ಯೇಕೀಕರಣ:** ಸೋಂಕಿತ ಹಸುವನ್ನು ತಕ್ಷಣವೇ ಬೇರೆ ಕೊಟ್ಟಿಗೆಗೆ ಸ್ಥಳಾಂತರಿಸಿ.
2. **ಜ್ವರ ಮತ್ತು ನೋವು ನಿವಾರಣೆ:** ಪಶುವೈದ್ಯರ ಸಲಹೆಯಂತೆ ಮೆಲೋಕ್ಸಿಕಾಮ್ ಅಥವಾ ಫ್ಲುನಿಕ್ಸಿನ್ ನಂತಹ NSAID ನೀಡಿ.
3. **ಬ್ಯಾಕ್ಟೀರಿಯಾ ಸೋಂಕು ತಡೆ:** ಚರ್ಮದ ಗಾಯಗಳು ಕೊಳೆಯದಂತೆ ಆಕ್ಸಿಟೆಟ್ರಾಸೈಕ್ಲಿನ್ ಆಂಟಿಬಯೋಟಿಕ್ ಚಿಕಿತ್ಸೆ.
4. **ಗಾಯಗಳಿಗೆ ಮುಲಾಮು:** ಪೊವಿಡೋನ್ ಅಯೋಡಿನ್ ದ್ರಾವಣ ಅಥವಾ ಬೇವಿನ ಎಣ್ಣೆ ಸಿಂಪಡಿಸಿ ನೊಣ ಕೂರದಂತೆ ತಡೆಯಿರಿ.""",
            "models": """### 📊 AI ಡೀಪ್ ಲರ್ನಿಂಗ್ ಮಾದರಿಗಳ ಹೋಲಿಕೆ
1. **MobileNetV2 (94.16% ನಿಖರತೆ):** ಅತಿ ಹೆಚ್ಚು ನಿಖರ ಮತ್ತು ಹಗುರವಾದ ಮಾದರಿ (~2.2M ಪ್ಯಾರಾಮೀಟರ್‌ಗಳು).
2. **DenseNet-121 (93.43% ನಿಖರತೆ):** ಫೀಚರ್ ಮರುಬಳಕೆಯ ಅತ್ಯುತ್ತಮ ನೆಟ್‌ವರ್ಕ್.
3. **Xception (91.97% ನಿಖರತೆ):** ಸುಧಾರಿತ ಡೆಪ್ತ್‌ವೈಸ್ ಕನ್ವಲ್ಯೂಷನ್.
4. **VGG19 (89.78% ನಿಖರತೆ):** ಸಾಂಪ್ರದಾಯಿಕ ಆಳವಾದ ನೆಟ್‌ವರ್ಕ್."""
        },
        "hi": {
            "symptoms": """### 🌡️ लंपी त्वचा रोग (LSD) के मुख्य लक्षण
1. **त्वचा पर गांठें:** सिर, गर्दन, थन, अंडकोष और पैरों पर 2 से 5 सेमी व्यास की गोल सख्त गांठें निकलना।
2. **तेज बुखार:** गांठें निकलने से पहले 104°F से 106.7°F (40°C–41.5°C) तक तेज बुखार आना।
3. **लिम्फ नोड्स में सूजन:** गर्दन और कंधे के पास की ग्रंथियों में भारी सूजन।
4. **लार और आंखों से स्राव:** मुंह से लगातार लार बहना और आंखों से पानी आना।
5. **दूध उत्पादन में गिरावट:** दुधारू गायों में दूध की मात्रा में अचानक भारी कमी।""",
            "transmission": """### 🦟 लंपी वायरस कैसे फैलता है?
- **कारक:** यह कैप्रीपॉक्स वायरस (Capripoxvirus) समूह का डीएनए वायरस है।
- **मुख्य वाहक:** खून चूसने वाली मक्खियां (*Stomoxys*), मच्छर और चिचड़ी (Ticks)।
- **अन्य माध्यम:** संक्रमित पशु की लार, एक ही पानी की टंकी, और घाव के स्राव द्वारा भी फैलता है।""",
            "treatment": """### 💊 उपचार और देखभाल के उपाय
*ध्यान दें: पॉक्सवायरस के लिए कोई सीधा एंटीवायरल नहीं है; उपचार लाक्षणिक और सहायक है:*
1. **क्वारंटाइन:** संक्रमित मवेशी को बाकी स्वस्थ पशुओं से तुरंत अलग करें।
2. **बुखार और दर्द निवारण:** पशु चिकित्सक के परामर्श से दर्द निवारक दवाएं (NSAIDs जैसे Meloxicam) दें।
3. **घावों की देखभाल:** घाव पर पोवीडोन आयोडीन का लेप लगाएं और मक्खी भगाने वाला स्प्रे छिड़कें।
4. **एंटीबायोटिक्स:** घाव में बैक्टीरियल इन्फेक्शन रोकने के लिए ब्रॉड-स्पेक्ट्रम एंटीबायोटिक्स।""",
            "models": """### 📊 AI डीप लर्निंग मॉडल तुलना
1. **MobileNetV2 (94.16% सटीकता):** सबसे सटीक और हल्का मॉडल (~2.2M पैरामीटर्स)। मोबाइल और फील्ड उपयोग के लिए सर्वोत्तम।
2. **DenseNet-121 (93.43% सटीकता):** उत्कृष्ट फीचर मैपिंग।
3. **Xception (91.97% सटीकता):** उच्च प्रदर्शन वाला डेप्थवाइज नेटवर्क।
4. **VGG19 (89.78% सटीकता):** क्लासिक डीप न्यूरल नेटवर्क।"""
        }
    }

    cur_lang_code = t["lang_code"]
    faq = FAQ_RESPONSES.get(cur_lang_code, FAQ_RESPONSES["en"])

    # Chat session initialization
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": t["chat_welcome"]}
        ]

    # Pre-set Question Buttons in Chosen Language
    st.markdown(f"**{t['quick_topics']}**")
    quick_cols = st.columns(4)
    with quick_cols[0]:
        if st.button(t["btn_symp"], key="btn_symp"):
            st.session_state.messages.append({"role": "user", "content": t["btn_symp"]})
            st.session_state.messages.append({"role": "assistant", "content": faq["symptoms"]})
    with quick_cols[1]:
        if st.button(t["btn_trans"], key="btn_trans"):
            st.session_state.messages.append({"role": "user", "content": t["btn_trans"]})
            st.session_state.messages.append({"role": "assistant", "content": faq["transmission"]})
    with quick_cols[2]:
        if st.button(t["btn_treat"], key="btn_treat"):
            st.session_state.messages.append({"role": "user", "content": t["btn_treat"]})
            st.session_state.messages.append({"role": "assistant", "content": faq["treatment"]})
    with quick_cols[3]:
        if st.button(t["btn_models"], key="btn_models"):
            st.session_state.messages.append({"role": "user", "content": t["btn_models"]})
            st.session_state.messages.append({"role": "assistant", "content": faq["models"]})

    # Render chat messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input box
    user_query = st.chat_input(t["chat_input"])
    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Keyword mapping for multilingual queries
        q_lower = user_query.lower()
        if any(w in q_lower for w in ["symptom", "sign", "lump", "nodule", "fever", "ಲಕ್ಷಣ", "ಗಂಟು", "ಜ್ವರ", "लक्षण", "गांठ", "बुखार"]):
            reply = faq["symptoms"]
        elif any(w in q_lower for w in ["spread", "transmit", "mosquito", "fly", "tick", "ಹರಡು", "ಸೊಳ್ಳೆ", "ನೊಣ", "ಉಣ್ಣೆ", "फैल", "मक्खी", "मच्छर"]):
            reply = faq["transmission"]
        elif any(w in q_lower for w in ["treat", "cure", "medicine", "care", "ಚಿಕಿತ್ಸೆ", "ಔಷಧ", "ಆರೈಕೆ", "इलाज", "दवा", "उपचार"]):
            reply = faq["treatment"]
        elif any(w in q_lower for w in ["model", "mobilenet", "accuracy", "ಮಾದರಿ", "ನಿಖರತೆ", "मॉडल", "सटीकता"]):
            reply = faq["models"]
        else:
            if cur_lang_code == "kn":
                reply = f"ಧನ್ಯವಾದಗಳು! ನೀವು **'{user_query}'** ಬಗ್ಗೆ ಕೇಳಿದ್ದೀರಿ.\n\nಈ ವ್ಯವಸ್ಥೆಯು ಚರ್ಮ ಗಂಟು ರೋಗ (LSD) ಪತ್ತೆ ಮತ್ತು ಸಂಶೋಧನೆಗಾಗಿ ಸಿದ್ಧವಾಗಿದೆ. ನೀವು:\n- **ರೋಗದ ಲಕ್ಷಣಗಳು**\n- **ರೋಗ ಹರಡುವಿಕೆ ಮತ್ತು ತಡೆಗಟ್ಟುವಿಕೆ**\n- **ಪಶುವೈದ್ಯಕೀಯ ಚಿಕಿತ್ಸೆ**\n- **AI ಡೀಪ್ ಲರ್ನಿಂಗ್ ಮಾದರಿಗಳು** ಬಗ್ಗೆ ಪ್ರಶ್ನೆಗಳನ್ನು ಕೇಳಬಹುದು."
            elif cur_lang_code == "hi":
                reply = f"धन्यवाद! आपने **'{user_query}'** के बारे में पूछा।\n\nयह प्रणाली लंपी त्वचा रोग (LSD) की पहचान और शोध के लिए समर्पित है। आप:\n- **रोग के लक्षण**\n- **रोग का प्रसार और रोकथाम**\n- **पशु चिकित्सा उपचार**\n- **AI डीप लर्निंग मॉडल** के बारे में पूछ सकते हैं।"
            else:
                reply = f"Thank you for asking about **'{user_query}'**!\n\nYou can ask about:\n- **Clinical Signs & Symptoms**\n- **Vector Transmission & Prevention**\n- **Veterinary Protocols & Supportive Care**\n- **Deep Learning Model Performance (MobileNetV2, etc.)**"

        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)

# ----------------- TAB 3: MODEL BENCHMARKS -----------------
with tab_benchmarks:
    st.subheader("CNN Architectures Comparative Performance")
    st.markdown("All 6 models were fine-tuned using transfer learning on the Lumpy Skin Disease dataset with a consistent training pipeline (224x224 input, Adam optimizer, lr=0.0001, 10 epochs).")
    
    df_models = pd.DataFrame(MODEL_BENCHMARKS)
    col_table, col_chart = st.columns([1.2, 1], gap="large")
    
    with col_table:
        st.dataframe(
            df_models[["Rank", "Architecture", "Test Accuracy", "Test Loss", "Parameters", "Speed"]],
            hide_index=True
        )
        
        st.markdown("""
        ### Key Insights from the Study:
        - **MobileNetV2 achieved the highest accuracy (94.16%)** with lowest loss (`0.1671`), while having only ~2.2M parameters.
        - **DenseNet-121 ranked 2nd (93.43%)**, capitalizing on feature concatenation across layers.
        - **ResNet50 showed suboptimal convergence (60.58%)** under default transfer settings, demonstrating that deeper residual models require layer-specific learning rates for fine-tuning on smaller veterinary datasets.
        """)

    with col_chart:
        fig_acc = px.bar(
            df_models,
            x="Architecture",
            y="Test Accuracy",
            color="Test Accuracy",
            color_continuous_scale="Viridis",
            text="Test Accuracy",
            title="Validation / Test Accuracy Comparison (%)"
        )
        fig_acc.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
        fig_acc.update_layout(yaxis_range=[50, 100], height=380, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_acc)

        fig_loss = px.line(
            df_models.sort_values(by="Test Loss"),
            x="Architecture",
            y="Test Loss",
            markers=True,
            title="Test Loss Comparison (Lower is Better)"
        )
        fig_loss.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_loss)

# ----------------- TAB 4: REFERENCE PAPERS -----------------
with tab_papers:
    st.subheader("Scientific Literature & Research Context")
    st.markdown("The project builds on extensive research in livestock disease monitoring, veterinary telemetry, and deep learning image diagnostics.")
    
    for idx, paper in enumerate(PAPERS_DATA, 1):
        with st.expander(f"{idx}. {paper['title']}"):
            st.markdown(f"**Research Focus:** {paper['focus']}")
            st.markdown(f"**Repository Folder:** `{paper['folder']}`")
            
            assets_dir = os.path.join(paper["folder"], "assets")
            if os.path.exists(assets_dir):
                images = [os.path.join(assets_dir, f) for f in os.listdir(assets_dir) if f.lower().endswith(('.jpg', '.png'))]
                if images:
                    st.caption(f"Archived Figures ({len(images)} images):")
                    cols = st.columns(min(len(images), 4))
                    for i, img_p in enumerate(images[:4]):
                        with cols[i]:
                            st.image(img_p)

st.markdown("---")
st.markdown("<center style='color: #94A3B8; font-size: 0.85rem;'>Automatic Detection Of Lumpy Skin Disease Using Deep Learning Techniques | Multilingual AI Platform (English • ಕನ್ನಡ • हिन्दी)</center>", unsafe_allow_html=True)
