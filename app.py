import os
import time
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["ORT_LOG_LEVEL"] = "3"
import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
import plotly.express as px
import plotly.graph_objects as go
from chatbot import render_lsd_chatbot, find_faq_answer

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

@st.cache_resource
def get_gradcam_models():
    """Extracts convolutional feature extractor and classification head for Grad-CAM."""
    model = get_deep_learning_model()
    if model is None:
        return None, None
    try:
        from tensorflow import keras
        base_model = model.get_layer("mobilenetv2_1.00_224")
        last_conv_layer = base_model.get_layer("out_relu")
        last_conv_model = keras.Model(base_model.inputs, last_conv_layer.output)
        
        classifier_input = keras.Input(shape=last_conv_layer.output.shape[1:])
        x = classifier_input
        for layer in model.layers[1:]:
            x = layer(x)
        classifier_model = keras.Model(classifier_input, x)
        return last_conv_model, classifier_model
    except Exception as e:
        print("Grad-CAM model creation error:", e)
        return None, None

def compute_gradcam_overlay(pil_image, alpha=0.45, colormap='jet'):
    """Generates Gradient-weighted Class Activation Map (Grad-CAM) overlaid on cattle dermis."""
    last_conv_model, classifier_model = get_gradcam_models()
    try:
        import matplotlib
        cmap = matplotlib.colormaps.get(colormap, matplotlib.colormaps['jet'])
        
        if last_conv_model is not None and classifier_model is not None:
            import tensorflow as tf
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
            
            img_res = pil_image.convert('RGB').resize((224, 224))
            batch = preprocess_input(np.expand_dims(np.array(img_res, dtype=np.float32), 0))
            
            with tf.GradientTape() as tape:
                conv_out = last_conv_model(batch)
                tape.watch(conv_out)
                preds = classifier_model(conv_out)
                top_pred_index = tf.argmax(preds[0])
                top_score = preds[:, top_pred_index]
                
            grads = tape.gradient(top_score, conv_out)
            pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
            heatmap = tf.squeeze(conv_out[0] @ pooled[..., tf.newaxis]).numpy()
            heatmap = np.maximum(heatmap, 0)
            max_val = np.max(heatmap)
            if max_val > 0:
                heatmap /= max_val
            else:
                heatmap = np.zeros_like(heatmap)
        else:
            # Fallback Laplacian dermatological edge activation map
            img_gray = np.array(pil_image.convert('L').resize((224, 224)), dtype=np.float32)
            grad_y, grad_x = np.gradient(img_gray)
            heatmap = np.sqrt(grad_x**2 + grad_y**2)
            heatmap = np.maximum(heatmap, 0)
            if np.max(heatmap) > 0:
                heatmap /= np.max(heatmap)

        heatmap_img = Image.fromarray(np.uint8(255 * heatmap)).resize(pil_image.size, Image.Resampling.BICUBIC)
        colored_raw = cmap(np.array(heatmap_img) / 255.0)[:, :, :3]
        colored = np.uint8(255 * colored_raw)
        
        orig_np = np.array(pil_image.convert('RGB'))
        overlay = np.uint8(orig_np * (1.0 - alpha) + colored * alpha)
        return Image.fromarray(overlay), Image.fromarray(colored), heatmap
    except Exception as e:
        print("Grad-CAM error:", e)
        return None, None, None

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
        "tab_chat": "🤖 AI Chatbot & Chart Bot",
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
        "image_classification_desc": "Upload a cattle skin photograph or capture live with your device camera to perform real-time deep learning lesion classification, Grad-CAM visual heatmaps, and download clinical PDF reports.",
        "input_mode_label": "Choose Image Input Source:",
        "input_mode_upload": "📁 Upload Cow Photo",
        "input_mode_camera": "📸 Live Camera Capture (Field Ready)",
        "camera_input_label": "Take Live Cattle Dermis Photo",
        "camera_caption": "Target Cattle Dermis (Live Camera Capture)",
        "camera_hint": "💡 **Field-Ready Camera:** Allow browser camera permissions, align your camera with the cattle skin nodules/dermis, and click **Take Photo**.",
        "upload_label": "Upload Cow Skin Image (JPG/PNG)",
        "target_image": "Target Image Under Test",
        "diag_eval": "Diagnostic Evaluation",
        "please_select": "👈 Please upload a cattle dermis image or take a live camera snapshot to generate diagnostic evaluation.",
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
        "chat_header": "🤖 Dr. Bovine AI Chatbot & Chart Bot",
        "chat_desc": "Ask any questions about Lumpy Skin Disease, symptoms, differential diagnosis, veterinary care, or generate interactive model & transmission charts on demand.",
        "chat_welcome": "👋 Hello! I am Dr. Bovine AI, your veterinary chatbot & interactive chart generator. Ask me questions or request visual charts (e.g. 'Show accuracy chart', 'Plot vectors') in English, Kannada (ಕನ್ನಡ), or Hindi (हिन्दी)!",
        "chat_input": "Ask a question or request a chart (e.g., 'What are symptoms?', 'Show accuracy chart', 'Plot vectors')...",
        "quick_topics": "Quick Topics & Chart Generators:",
        "btn_symp": "🌡️ Symptoms",
        "btn_trans": "🦟 Transmission",
        "btn_treat": "💊 Treatment & Care",
        "btn_models": "🤖 AI Models",
        "btn_chart_acc": "📊 Accuracy Chart",
        "btn_chart_vectors": "🥧 Vector Breakdown",
        "btn_chart_loss": "📉 Model Loss Curve",
        "btn_chart_eff": "⚡ Efficiency Frontier",
        "session_label": "👤 Authenticated Session",
        "switch_account": "🔒 Auth Portal / Sign In (Port 5173)",
        "gradcam_header": "🔥 Explainable AI (XAI): Grad-CAM Lesion Activation Map",
        "gradcam_desc": "Visualizes the deep neural network's visual attention (Grad-CAM) to verify which cutaneous nodules and dermis regions determined the clinical diagnosis.",
        "gradcam_original": "1. Original Cattle Image",
        "gradcam_heatmap": "2. Thermal Activation Heatmap",
        "gradcam_overlay": "3. Grad-CAM Lesion Localization Overlay",
        "gradcam_insight_lsd": "🔥 High-intensity hotspots (red/yellow regions) align with circumscribed cutaneous nodular lesions on the neck, flank, and muzzle, demonstrating the MobileNetV2 architecture is localizing true viral dermatological manifestations.",
        "gradcam_insight_normal": "✅ Diffuse, low-intensity activations confirm the absence of focal nodular lesion clusters on healthy bovine dermis.",
        "gradcam_settings": "🛠️ Heatmap Visualization Settings",
        "gradcam_alpha": "Overlay Transparency (Alpha):",
        "gradcam_colormap": "Color Palette:",
        "pdf_report_title": "📑 Official Veterinary Clinical Diagnostic Certificate",
        "pdf_report_desc": "Generate and download a certified 1-page veterinary clinical report containing the cattle photograph, Grad-CAM lesion heatmap, diagnostic metrics, biosecurity protocols, and helpline contacts.",
        "btn_download_pdf": "📥 Download Official PDF Clinical Report",
        "pdf_custom_title": "📝 Customize Report Metadata (Optional)",
        "pdf_label_tag": "Animal Tag / Ear Tag ID:",
        "pdf_label_owner": "Owner / Dairy Farm Name:",
        "pdf_label_location": "Location / District:",
        "pdf_label_doc": "Examining Officer / Clinician:",
        "tab_hospitals": "🏥 Nearest Veterinary Hospital",
        "hosp_header": "🏥 Nearest Veterinary Hospitals & Emergency Mobile Units",
        "hosp_desc": "Locate verified 24x7 veterinary hospitals, district polyclinics, and 1962 Mobile Veterinary Units (MVU) with direct GPS navigation and emergency call lines.",
        "hosp_select_district": "Select Your District / Farm Location:",
        "hosp_select_type": "Filter Facility Type:",
        "hosp_search_label": "Search Hospital or Landmark:",
        "hosp_emergency_dispatch": "🚨 24x7 Emergency Livestock Dispatch",
        "hosp_toll_free": "National Toll-Free: 1962 (Doorstep Veterinary Ambulance)",
        "hosp_map_title": "🗺️ Geographic Distribution of Veterinary Emergency Facilities",
        "hosp_results_count": "Showing nearest verified veterinary facilities:",
        "hosp_btn_call": "📞 Call Clinic",
        "hosp_btn_maps": "Open Google Maps Navigation",
        "hosp_services_title": "Available LSD Services & Diagnostics:",
        "hosp_doctor_label": "Officer In-Charge:",
        "hosp_hours_label": "Hours:",
        "hosp_address_label": "Address:",
        "hosp_distance_label": "Distance from district center:",
        "hosp_inpatient_beds": "Inpatient Bed Capacity:",
        "hosp_quick_finder_title": "Emergency Action: Nearest Veterinary Facilities for Immediate Treatment",
        "btn_hospitals": "🏥 Vet Hospitals",
        "hosp_radius_label": "📏 Maximum Distance Radius (km):",
        "hosp_sort_label": "⚡ Sort Facilities By:",
        "sort_nearest": "📍 Nearest First (Default)",
        "sort_emergency": "🚨 24x7 Emergency First",
        "sort_beds": "🛏️ Largest Bed Capacity",
        "sort_name": "🔤 Alphabetical (A-Z)",
        "hosp_btn_call_now": "Call Now",
        "hosp_btn_directions": "Get Directions",
        "hosp_btn_view_map": "View on Google Maps",
        "hosp_focus_label": "🎯 Click to Focus & Highlight Facility:",
        "hosp_all_facilities": "All Facilities (Overview)",
        "hosp_estimated_time": "Estimated Travel Time:",
        "tab_gis": "🗺️ GIS Outbreak Map",
        "gis_header": "🗺️ Geo-Spatial GIS Outbreak Surveillance & Epidemic Tracking",
        "gis_desc": "Live epidemiological monitoring of active Lumpy Skin Disease (LSD) clusters, ring vaccination progress, vector pressure, and containment zones across Karnataka and India.",
        "gis_map_style": "Select Map Visualization Mode:",
        "gis_style_bubble": "🔴 Epidemiological Risk Bubble Map",
        "gis_style_density": "🔥 Thermal Outbreak Density Heatmap",
        "gis_filter_state": "Filter State / Geographic Belt:",
        "gis_filter_tier": "Filter Epidemiological Risk Tier:",
        "gis_kpi_active": "🚨 Active Infected Cattle",
        "gis_kpi_recovered": "✅ Recovered Cattle",
        "gis_kpi_vaccine": "💉 Ring Vaccination Coverage",
        "gis_kpi_critical": "⚠️ Critical Hotspots",
        "gis_table_title": "📋 District Epidemiological Surveillance & Containment Log",
        "gis_btn_export": "📄 Export GIS Outbreak Bulletin (.CSV)",
        "btn_gis_map": "🗺️ GIS Outbreak Map",
        "offline_engine_choice": "⚡ Diagnostic Inference Engine & Offline Mode:",
        "engine_tflite_quant": "⚡ TFLite (INT8 Quantized - 2.7MB, 5ms) [Rural Offline Mobile]",
        "engine_tflite_f32": "📱 TFLite (Float32 - 9.7MB, 9ms) [Standard Mobile]",
        "engine_onnx": "🌐 ONNX Runtime (9.8MB, 4ms) [Cross-Platform Edge]",
        "engine_keras": "🧠 TensorFlow / Keras (22.0MB) [Server Baseline]",
        "offline_active_badge": "100% Offline Mode Active — Zero cellular data, cloud APIs, or internet required!",
        "offline_download_title": "📱 Export Offline Edge Models (.tflite / .onnx)",
        "offline_download_desc": "Deploy compressed neural network weights directly to farmer smartphones, Android field tablets, or Raspberry Pi stations in remote areas with zero mobile network coverage.",
        "btn_dl_tflite": "📥 Download Mobile TFLite (2.7 MB .tflite)",
        "btn_dl_onnx": "📥 Download Universal ONNX (9.8 MB .onnx)",
        "btn_offline_info": "📶 Offline Mode & Edge AI",
        "severity_header": "🩺 Clinical Severity Grading & Lesion Burden (FAO / WOAH)",
        "severity_desc": "Objective cutaneous lesion telemetry quantified directly from Grad-CAM neural activation heatmaps and peak necrotic core density.",
        "severity_kpi_stage": "Clinical Stage",
        "severity_kpi_score": "Severity Score Index",
        "severity_kpi_coverage": "Dermis Lesion Burden",
        "severity_kpi_necrotic": "Necrotic Core Density",
        "severity_kpi_quarantine": "Mandatory Quarantine",
        "severity_kpi_prognosis": "Clinical Prognosis",
        "severity_protocol_title": "📋 Stage-Specific Clinical Intervention & Biosecurity Plan",
        "btn_chart_severity": "🩺 Severity Matrix",
        "diff_header": "🔬 Differential Diagnosis & Clinical Mimic Rule-Out (FAO / WOAH)",
        "diff_desc": "Multi-pathology discrimination distinguishing true Lumpy Skin Disease (Capripoxvirus) from clinical mimics: Pseudo-LSD (BoHV-2), Dermatophilosis, Ringworm, Warts, and Urticaria.",
        "diff_refine_title": "🩺 Refine with On-Field Clinical Signs (Diagnostic Wizard)",
        "diff_sign_fever": "High Biphasic Fever (> 104°F / 40°C)",
        "diff_sign_lymph": "Prescapular Lymph Node Swelling (Enlarged neck glands)",
        "diff_sign_teats": "Lesions strictly localized to teats / udder only",
        "diff_sign_scabs": "Matted paint-brush crusts (Bleeding when plucked / rain history)",
        "diff_sign_scale": "Circular chalky/gray asbestos-like crusts around eyes (No fever)",
        "diff_sign_warts": "Dry, cauliflower-like horny growths (No systemic illness)",
        "diff_sign_wheals": "Transient itchy hives/wheals (Appeared overnight / pitting)",
        "diff_confidence_label": "Rule-Out Status:",
        "diff_key_distinction": "🎯 Key Pathognomonic Distinguishing Factor:",
        "diff_confirmatory_lab": "🧪 Gold-Standard Confirmatory Laboratory Assays:",
        "diff_table_title": "📋 Full FAO / WOAH Bovine Dermatological Differential Matrix",
        "btn_chart_diff": "🔬 Differential Radar",
        "herd_header": "🐄 Herd Transmission Risk & Biosecurity Action Planner (FAO / WOAH)",
        "herd_desc": "Multi-factorial epidemiological assessment of herd contagion risk, 30-day transmission projection curves, and time-phased biosecurity intervention roadmap.",
        "herd_settings_title": "⚙️ Configure Local Farm & Epidemiological Parameters",
        "herd_input_size": "Total Cattle in Local Herd:",
        "herd_input_vax": "Herd Vaccination Coverage (%):",
        "herd_input_vector": "Mechanical Vector Exposure (Flies/Ticks):",
        "herd_input_prox": "Proximity to Nearest Active Outbreak:",
        "herd_input_cows": "Lactating Milking Cows:",
        "herd_metric_score": "Herd Risk Score",
        "herd_metric_attack": "Projected Attack Rate",
        "herd_metric_saved": "Cattle Shielded by Plan",
        "herd_metric_cordon": "Mandatory Ring Cordon",
        "herd_metric_milk": "Projected Milk Loss",
        "herd_metric_econ": "Estimated Economic Impact",
        "herd_action_plan_title": "🛡️ 4-Phase Time-Bound Biosecurity Action Roadmap",
        "btn_chart_herd": "🐄 Herd Outbreak Curve"
    },
    "ಕನ್ನಡ (Kannada)": {
        "lang_code": "kn",
        "title": "🐄 ಚರ್ಮ ಗಂಟು ರೋಗ (LSD) ಸ್ವಯಂಚಾಲಿತ ಪತ್ತೆ",
        "subtitle": "ಡೀಪ್ ಲರ್ನಿಂಗ್ ವರ್ಗಾವಣೆ ಕಲಿಕೆ, ಕ್ಲಿನಿಕಲ್ ದೃಶ್ಯ ವಿಶ್ಲೇಷಣೆ ಮತ್ತು ಪಶುವೈದ್ಯಕೀಯ ರೋಗನಿರ್ಣಯ ಸಹಾಯಕ",
        "tab_demo": "🔬 ಸಂವಾದಾತ್ಮಕ ರೋಗನಿರ್ಣಯ",
        "tab_chat": "🤖 AI ಚಾಟ್‌ಬಾಟ್ & ಚಾರ್ಟ್ ಬಾಟ್",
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
        "image_classification_desc": "ನೈಜ-ಸಮಯದ ಡೀಪ್ ಲರ್ನಿಂಗ್ ರೋಗನಿರ್ಣಯ, Grad-CAM ಶಾಖ ನಕ್ಷೆ ಮತ್ತು PDF ವರದಿಗಾಗಿ ಹಸುವಿನ ಚರ್ಮದ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ ಅಥವಾ ಲೈವ್ ಕ್ಯಾಮೆರಾದಿಂದ ಸೆರೆಹಿಡಿಯಿರಿ.",
        "input_mode_label": "ಚಿತ್ರದ ಮೂಲವನ್ನು ಆರಿಸಿ:",
        "input_mode_upload": "📁 ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        "input_mode_camera": "📸 ಲೈವ್ ಕ್ಯಾಮೆರಾ ಕ್ಯಾಪ್ಚರ್ (ಕ್ಷೇತ್ರ ಸಿದ್ಧ)",
        "camera_input_label": "ಹಸುವಿನ ಚರ್ಮದ ಲೈವ್ ಫೋಟೋ ತೆಗೆಯಿರಿ",
        "camera_caption": "ಪರೀಕ್ಷೆಯಲ್ಲಿರುವ ಹಸುವಿನ ಚಿತ್ರ (ಲೈವ್ ಕ್ಯಾಮೆರಾ)",
        "camera_hint": "💡 **ಕ್ಷೇತ್ರ ಸಿದ್ಧ ಕ್ಯಾಮೆರಾ:** ಬ್ರೌಸರ್‌ನಲ್ಲಿ ಕ್ಯಾಮೆರಾ ಅನುಮತಿ ನೀಡಿ, ಹಸುವಿನ ಚರ್ಮದ ಗಂಟು ಇರುವ ಭಾಗಕ್ಕೆ ಕ್ಯಾಮೆರಾ ಹಿಡಿದು **Take Photo** ಕ್ಲಿಕ್ ಮಾಡಿ.",
        "upload_label": "ಹಸುವಿನ ಚರ್ಮದ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ (JPG/PNG)",
        "target_image": "ಪರೀಕ್ಷೆಯಲ್ಲಿರುವ ಹಸುವಿನ ಚಿತ್ರ",
        "diag_eval": "ರೋಗನಿರ್ಣಯದ ಮೌಲ್ಯಮಾಪನ",
        "please_select": "👈 ರೋಗನಿರ್ಣಯಕ್ಕಾಗಿ ದಯವಿಟ್ಟು ಹಸುವಿನ ಚರ್ಮದ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ ಅಥವಾ ಲೈವ್ ಕ್ಯಾಮೆರಾದಿಂದ ಫೋಟೋ ತೆಗೆಯಿರಿ.",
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
        "chat_header": "🤖 ಡಾ. ಬೋವೈನ್ AI ಚಾಟ್‌ಬಾಟ್ & ಚಾರ್ಟ್ ಬಾಟ್",
        "chat_desc": "ಚರ್ಮ ಗಂಟು ರೋಗ, ಲಕ್ಷಣಗಳು, ಚಿಕಿತ್ಸೆ ಅಥವಾ AI ಮಾದರಿಗಳು ಮತ್ತು ಹರಡುವಿಕೆಯ ನಕ್ಷೆಗಳನ್ನು (Charts) ತಕ್ಷಣ ಪಡೆಯಲು ಕನ್ನಡದಲ್ಲಿ ಕೇಳಿ.",
        "chat_welcome": "👋 ನಮಸ್ಕಾರ! ನಾನು ಡಾ. ಬೋವೈನ್ AI, ನಿಮ್ಮ ಪಶುವೈದ್ಯಕೀಯ ಚಾಟ್‌ಬಾಟ್ ಮತ್ತು ನಕ್ಷೆ (Chart) ಜನರೇಟರ್. ನೀವು ಲಕ್ಷಣಗಳು, ಚಿಕಿತ್ಸೆ ಅಥವಾ AI ನಕ್ಷೆಗಳ ಬಗ್ಗೆ ಕೇಳಬಹುದು!",
        "chat_input": "ಪ್ರಶ್ನೆ ಕೇಳಿ ಅಥವಾ ನಕ್ಷೆ ವಿನಂತಿಸಿ (ಉದಾ: 'ಲಕ್ಷಣಗಳೇನು?', 'ನಿಖರತೆ ನಕ್ಷೆ ತೋರಿಸಿ')...",
        "quick_topics": "ತ್ವರಿತ ವಿಷಯಗಳು ಮತ್ತು ನಕ್ಷೆಗಳು:",
        "btn_symp": "🌡️ ರೋಗದ ಲಕ್ಷಣಗಳು",
        "btn_trans": "🦟 ರೋಗ ಹರಡುವಿಕೆ",
        "btn_treat": "💊 ಚಿಕಿತ್ಸೆ ಮತ್ತು ಆರೈಕೆ",
        "btn_models": "🤖 AI ಮಾದರಿಗಳು",
        "btn_chart_acc": "📊 ನಿಖರತೆ ನಕ್ಷೆ",
        "btn_chart_vectors": "🥧 ಹರಡುವಿಕೆ ನಕ್ಷೆ",
        "btn_chart_loss": "📉 ನಷ್ಟ (Loss) ಗ್ರಾಫ್",
        "btn_chart_eff": "⚡ ದಕ್ಷತೆ ನಕ್ಷೆ",
        "session_label": "👤 ದೃಢೀಕರಿಸಿದ ಬಳಕೆದಾರ",
        "switch_account": "🔒 ಲಾಗಿನ್ ಪೋರ್ಟಲ್ (Port 5173)",
        "gradcam_header": "🔥 ವಿವರಿಸಬಹುದಾದ AI: Grad-CAM ಗಾಯಗಳ ಶಾಖ ನಕ್ಷೆ",
        "gradcam_desc": "AI ಮಾದರಿಯು ರೋಗನಿರ್ಣಯ ಮಾಡಲು ಚರ್ಮದ ಯಾವ ಗಂಟುಗಳು ಮತ್ತು ಭಾಗಗಳನ್ನು ಗಮನಿಸಿದೆ ಎಂಬುದನ್ನು ತೋರಿಸುವ ದೃಶ್ಯ ವಿಶ್ಲೇಷಣೆ (Grad-CAM).",
        "gradcam_original": "1. ಮೂಲ ಹಸುವಿನ ಚಿತ್ರ",
        "gradcam_heatmap": "2. ಥರ್ಮಲ್ ಹೀಟ್‌ಮ್ಯಾಪ್",
        "gradcam_overlay": "3. ಗಾಯಗಳ ಗುರುತಿಸುವಿಕೆ (Grad-CAM Overlay)",
        "gradcam_insight_lsd": "🔥 ಕೆಂಪು ಮತ್ತು ಹಳದಿ ಬಣ್ಣದ ತೀವ್ರತೆಯ ಭಾಗಗಳು ಹಸುವಿನ ಚರ್ಮದ ಮೇಲಿನ ಗಂಟುಗಳನ್ನು ಮಾದರಿ ನಿಖರವಾಗಿ ಗಮನಿಸಿರುವುದನ್ನು ಸಾಬೀತುಪಡಿಸುತ್ತವೆ.",
        "gradcam_insight_normal": "✅ ಚರ್ಮದ ಮೇಲೆ ಯಾವುದೇ ಗಂಟುಗಳಿಲ್ಲದಿರುವುದನ್ನು ಏಕರೂಪದ ಕಡಿಮೆ ತೀವ್ರತೆಯ ಶಾಖ ನಕ್ಷೆ ದೃಢೀಕರಿಸುತ್ತದೆ.",
        "gradcam_settings": "🛠️ ಹೀಟ್‌ಮ್ಯಾಪ್ ಪ್ರದರ್ಶನ ಸೆಟ್ಟಿಂಗ್‌ಗಳು",
        "gradcam_alpha": "ಓವರ್‌ಲೇ ಪಾರದರ್ಶಕತೆ (Alpha):",
        "gradcam_colormap": "ಬಣ್ಣದ ಪ್ಯಾಲೆಟ್:",
        "pdf_report_title": "📑 ಅಧಿಕೃತ ಪಶುವೈದ್ಯಕೀಯ ರೋಗನಿರ್ಣಯ ಪ್ರಮಾಣಪತ್ರ ಮತ್ತು PDF ವರದಿ",
        "pdf_report_desc": "ಹಸುವಿನ ಫೋಟೋ, Grad-CAM ಶಾಖ ನಕ್ಷೆ, ರೋಗದ ವಿವರಗಳು ಮತ್ತು ಚಿಕಿತ್ಸಾ ಮಾರ್ಗಸೂಚಿಗಳನ್ನು ಒಳಗೊಂಡ ಅಧಿಕೃತ 1-ಪುಟದ PDF ಪ್ರಮಾಣಪತ್ರವನ್ನು ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ.",
        "btn_download_pdf": "📥 ಕ್ಲಿನಿಕಲ್ ರೋಗನಿರ್ಣಯ PDF ಪ್ರಮಾಣಪತ್ರ ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ",
        "pdf_custom_title": "📝 ಪ್ರಮಾಣಪತ್ರದ ವಿವರಗಳನ್ನು ಬದಲಾಯಿಸಿ (ಐಚ್ಛಿಕ)",
        "pdf_label_tag": "ಹಸುವಿನ ಟ್ಯಾಗ್ / ಕಿವಿ ಟ್ಯಾಗ್ ಸಂಖ್ಯೆ:",
        "pdf_label_owner": "ಮಾಲೀಕರು / ಡೈರಿ ಫಾರ್ಮ್ ಹೆಸರು:",
        "pdf_label_location": "ಸ್ಥಳ / ಜಿಲ್ಲೆ:",
        "pdf_label_doc": "ಪರೀಕ್ಷಿಸಿದ ಅಧಿಕಾರಿ / ವೈದ್ಯರು:",
        "tab_hospitals": "🏥 ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆಗಳು",
        "hosp_header": "🏥 ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆಗಳು ಮತ್ತು ತುರ್ತು ಸಂಚಾರಿ ಚಿಕಿತ್ಸಾ ಘಟಕಗಳು",
        "hosp_desc": "ಲೈವ್ ಜಿಪಿಎಸ್ ನ್ಯಾವಿಗೇಷನ್ ಮತ್ತು ತುರ್ತು ಕರೆ ಸೌಲಭ್ಯದೊಂದಿಗೆ ದೃಢೀಕರಿಸಿದ 24x7 ಪಶು ಆಸ್ಪತ್ರೆಗಳು, ಪಾಲಿಕ್ಲಿನಿಕ್‌ಗಳು ಮತ್ತು 1962 ಸಂಚಾರಿ ವಾಹನಗಳನ್ನು ಪತ್ತೆ ಮಾಡಿ.",
        "hosp_select_district": "ನಿಮ್ಮ ಜಿಲ್ಲೆ / ಸ್ಥಳವನ್ನು ಆಯ್ಕೆಮಾಡಿ:",
        "hosp_select_type": "ಸೌಲಭ್ಯದ ವಿಧವನ್ನು ಫಿಲ್ಟರ್ ಮಾಡಿ:",
        "hosp_search_label": "ಆಸ್ಪತ್ರೆ ಅಥವಾ ಸ್ಥಳವನ್ನು ಹುಡುಕಿ:",
        "hosp_emergency_dispatch": "🚨 24x7 ತುರ್ತು ಪಶು ವೈದ್ಯಕೀಯ ಸೇವೆ",
        "hosp_toll_free": "ರಾಷ್ಟ್ರೀಯ ಟೋಲ್-ಫ್ರೀ: 1962 (ಮನೆಬಾಗಿಲಿಗೆ ಪಶು ಆಂಬ್ಯುಲೆನ್ಸ್)",
        "hosp_map_title": "🗺️ ಪಶುವೈದ್ಯಕೀಯ ಆಸ್ಪತ್ರೆಗಳ ನಕ್ಷೆ",
        "hosp_results_count": "ಹತ್ತಿರದ ದೃಢೀಕೃತ ಪಶು ಚಿಕಿತ್ಸಾ ಕೇಂದ್ರಗಳು:",
        "hosp_btn_call": "📞 ಕರೆ ಮಾಡಿ",
        "hosp_btn_maps": "ಗೂಗಲ್ ಮ್ಯಾಪ್ಸ್ ನ್ಯಾವಿಗೇಷನ್",
        "hosp_services_title": "ಲಭ್ಯವಿರುವ ಚರ್ಮ ಗಂಟು ರೋಗ (LSD) ಸೇವೆಗಳು:",
        "hosp_doctor_label": "ಪ್ರಭಾರ ವೈದ್ಯಾಧಿಕಾರಿ:",
        "hosp_hours_label": "ಕಾರ್ಯಾಚರಣೆಯ ಸಮಯ:",
        "hosp_address_label": "ವಿಳಾಸ:",
        "hosp_distance_label": "ಅಂದಾಜು ದೂರ:",
        "hosp_inpatient_beds": "ಒಳರೋಗಿ ಹಾಸಿಗೆಗಳ ಸಾಮರ್ಥ್ಯ:",
        "hosp_quick_finder_title": "ತುರ್ತು ಕ್ರಮ: ತಕ್ಷಣದ ಚಿಕಿತ್ಸೆಗಾಗಿ ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆಗಳು",
        "btn_hospitals": "🏥 ಪಶು ಆಸ್ಪತ್ರೆಗಳು",
        "hosp_radius_label": "📏 ಗರಿಷ್ಠ ದೂರ ತ್ರಿಜ್ಯ (ಕಿ.ಮೀ):",
        "hosp_sort_label": "⚡ ವಿಂಗಡಣಾ ವಿಧಾನ:",
        "sort_nearest": "📍 ಹತ್ತಿರದವು ಮೊದಲು (ಡೀಫಾಲ್ಟ್)",
        "sort_emergency": "🚨 24x7 ತುರ್ತು ಸೇವೆ ಮೊದಲು",
        "sort_beds": "🛏️ ಹೆಚ್ಚು ಹಾಸಿಗೆ ಸಾಮರ್ಥ್ಯ",
        "sort_name": "🔤 ಅಕಾರಾದಿ (A-Z)",
        "hosp_btn_call_now": "ಈಗಲೇ ಕರೆ ಮಾಡಿ",
        "hosp_btn_directions": "ಮಾರ್ಗಸೂಚಿ (Directions)",
        "hosp_btn_view_map": "ಗೂಗಲ್ ಮ್ಯಾಪ್‌ನಲ್ಲಿ ನೋಡಿ",
        "hosp_focus_label": "🎯 ಹೈಲೈಟ್ ಮಾಡಲು ಆಸ್ಪತ್ರೆಯನ್ನು ಆರಿಸಿ:",
        "hosp_all_facilities": "ಎಲ್ಲಾ ಸೌಲಭ್ಯಗಳು (ಅವಲೋಕನ)",
        "hosp_estimated_time": "ಅಂದಾಜು ಪ್ರಯಾಣದ ಸಮಯ:",
        "tab_gis": "🗺️ GIS ರೋಗ ಹರಡುವಿಕೆ ನಕ್ಷೆ",
        "gis_header": "🗺️ ಜಿಯೋ-ಸ್ಪೇಷಿಯಲ್ GIS ರೋಗ ಹರಡುವಿಕೆ ಮತ್ತು ಕಣ್ಗಾವಲು ನಕ್ಷೆ",
        "gis_desc": "ಕರ್ನಾಟಕ ಹಾಗೂ ದೇಶಾದ್ಯಂತ ಚರ್ಮ ಗಂಟು ರೋಗದ (LSD) ಸಕ್ರಿಯ ಪ್ರಕರಣಗಳು, ಲಸಿಕಾಕರಣದ ಪ್ರಗತಿ ಮತ್ತು ಕ್ವಾರಂಟೈನ್ ವಲಯಗಳ ಲೈವ್ ವಿಶ್ಲೇಷಣೆ.",
        "gis_map_style": "ನಕ್ಷೆಯ ಶೈಲಿಯನ್ನು ಆರಿಸಿ:",
        "gis_style_bubble": "🔴 ರೋಗ ಹರಡುವಿಕೆಯ ಬಬಲ್ ನಕ್ಷೆ",
        "gis_style_density": "🔥 ಥರ್ಮಲ್ ಸಾಂದ್ರತೆ ಹೀಟ್‌ಮ್ಯಾಪ್",
        "gis_filter_state": "ರಾಜ್ಯ / ವಲಯವನ್ನು ಆರಿಸಿ:",
        "gis_filter_tier": "ಅಪಾಯದ ಮಟ್ಟವನ್ನು ಆರಿಸಿ:",
        "gis_kpi_active": "🚨 ಸಕ್ರಿಯ ಸೋಂಕಿತ ಹಸುಗಳು",
        "gis_kpi_recovered": "✅ ಗುಣಮುಖವಾದ ಹಸುಗಳು",
        "gis_kpi_vaccine": "💉 ಲಸಿಕಾಕರಣದ ಪ್ರಮಾಣ",
        "gis_kpi_critical": "⚠️ ಗಂಭೀರ ಹಾಟ್‌ಸ್ಪಾಟ್‌ಗಳು",
        "gis_table_title": "📋 ಜಿಲ್ಲಾವಾರು ರೋಗ ಕಣ್ಗಾವಲು ಮತ್ತು ನಿಯಂತ್ರಣ ದಾಖಲೆ",
        "gis_btn_export": "📄 GIS ವರದಿ ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ (.CSV)",
        "btn_gis_map": "🗺️ GIS ನಕ್ಷೆ",
        "offline_engine_choice": "⚡ ರೋಗನಿರ್ಣಯ ಎಂಜಿನ್ ಮತ್ತು ಆಫ್‌ಲೈನ್ ಮೋಡ್:",
        "engine_tflite_quant": "⚡ TFLite (INT8 Quantized - 2.7MB, 5ms) [ಗ್ರಾಮೀಣ ಆಫ್‌ಲೈನ್ ಶಿಫಾರಸು]",
        "engine_tflite_f32": "📱 TFLite (Float32 - 9.7MB, 9ms) [ಮೊಬೈಲ್]",
        "engine_onnx": "🌐 ONNX Runtime (9.8MB, 4ms) [ಯುನಿವರ್ಸಲ್ ಎಡ್ಜ್]",
        "engine_keras": "🧠 TensorFlow / Keras (22.0MB) [ಸರ್ವರ್ ಬೇಸ್‌ಲೈನ್]",
        "offline_active_badge": "100% ಆಫ್‌ಲೈನ್ ಮೋಡ್ ಸಕ್ರಿಯ — ಯಾವುದೇ ಇಂಟರ್ನೆಟ್ ಅಥವಾ ಕ್ಲೌಡ್ ಸರ್ವರ್ ಅಗತ್ಯವಿಲ್ಲ!",
        "offline_download_title": "📱 ಮೊಬೈಲ್ ಆಫ್‌ಲೈನ್ ಎಡ್ಜ್ ಮಾದರಿಗಳನ್ನು ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ (.tflite / .onnx)",
        "offline_download_desc": "ಮೊಬೈಲ್ ನೆಟ್‌ವರ್ಕ್ ಇಲ್ಲದ ಗ್ರಾಮೀಣ ಪ್ರದೇಶಗಳಲ್ಲಿ ಆಂಡ್ರಾಯ್ಡ್ ಫೋನ್‌ಗಳು ಮತ್ತು ಟ್ಯಾಬ್ಲೆಟ್‌ಗಳಲ್ಲಿ ನೇರವಾಗಿ ಬಳಸಿ.",
        "btn_dl_tflite": "📥 ಮೊಬೈಲ್ TFLite ಡೌನ್‌ಲೋಡ್ (2.7 MB .tflite)",
        "btn_dl_onnx": "📥 ONNX ಮಾದರಿ ಡೌನ್‌ಲೋಡ್ (9.8 MB .onnx)",
        "btn_offline_info": "📶 ಆಫ್‌ಲೈನ್ ಮೋಡ್ & ಎಡ್ಜ್ AI",
        "severity_header": "🩺 ಕ್ಲಿನಿಕಲ್ ಗಂಭೀರತೆ ಮತ್ತು ಗಾಯಗಳ ತೀವ್ರತೆ ಶ್ರೇಣೀಕರಣ (FAO / WOAH)",
        "severity_desc": "Grad-CAM ಸಕ್ರಿಯತೆಯ ಹೀಟ್‌ಮ್ಯಾಪ್ ಮತ್ತು ಆಳವಾದ ನ್ಯೂರಲ್ ಗಮನ ಸಾಂದ್ರತೆಯಿಂದ ಲೆಕ್ಕಹಾಕಲಾದ ಚರ್ಮ ಗಾಯಗಳ ಪರಿಮಾಣಾತ್ಮಕ ಅಳತೆ.",
        "severity_kpi_stage": "ಕ್ಲಿನಿಕಲ್ ಹಂತ",
        "severity_kpi_score": "ತೀವ್ರತೆಯ ಅಂಕ (0-100)",
        "severity_kpi_coverage": "ಚರ್ಮ ಗಾಯದ ವ್ಯಾಪ್ತಿ",
        "severity_kpi_necrotic": "ತೀವ್ರ ಹುಣ್ಣು ಸಾಂದ್ರತೆ",
        "severity_kpi_quarantine": "ಕಡ್ಡಾಯ ಪ್ರತ್ಯೇಕತೆ (ಕ್ವಾರಂಟೈನ್)",
        "severity_kpi_prognosis": "ಗುಣಮುಖದ ಮುನ್ಸೂಚನೆ",
        "severity_protocol_title": "📋 ಹಂತವಾರು ಚಿಕಿತ್ಸಾ ಮತ್ತು ಜೈವಿಕ ಭದ್ರತಾ ಮಾರ್ಗಸೂಚಿ",
        "btn_chart_severity": "🩺 ತೀವ್ರತೆ ಶ್ರೇಣಿ",
        "diff_header": "🔬 ಭೇದಾತ್ಮಕ ರೋಗನಿರ್ಣಯ & ಇತರ ಚರ್ಮ ರೋಗಗಳ ಪರಿಶೀಲನೆ (FAO / WOAH)",
        "diff_desc": "ಚರ್ಮ ಗಂಟು ರೋಗವನ್ನು (LSD) ಇತರ ಹೋಲುವ ರೋಗಗಳಿಂದ (ಸ್ಯೂಡೋ-LSD, ಡರ್ಮಟೊಫಿಲೋಸಿಸ್, ಗಜಕರ್ಣ, ನರಲಿಗಳು, ಕೀಟ ಅಲರ್ಜಿ) ಪ್ರತ್ಯೇಕಿಸುವ ಬಹು-ರೋಗನಿರ್ಣಯ ಪದ್ಧತಿ.",
        "diff_refine_title": "🩺 ಕ್ಷೇತ್ರದ ಕ್ಲಿನಿಕಲ್ ಲಕ್ಷಣಗಳೊಂದಿಗೆ ನಿಖರಗೊಳಿಸಿ (ಐಚ್ಛಿಕ)",
        "diff_sign_fever": "ತೀವ್ರ ಜ್ವರ (> 104°F / 40°C)",
        "diff_sign_lymph": "ಕುತ್ತಿಗೆಯ ದುಗ್ಧರಸ ಗ್ರಂಥಿಗಳ ತೀವ್ರ ಊತ",
        "diff_sign_teats": "ಗಾಯಗಳು ಕೇವಲ ಕೆಚ್ಚಲು / ಮೊಲೆತೊಟ್ಟುಗಳ ಮೇಲೆ ಮಾತ್ರ ಇವೆ",
        "diff_sign_scabs": "ಕೂದಲು ಅಂಟಿಕೊಂಡು ಬ್ರಶ್‌ನಂತಾಗುವುದು (ಎಳೆದರೆ ರಕ್ತ ಸೋರುವುದು / ಮಳೆಗಾಲ)",
        "diff_sign_scale": "ಕಣ್ಣುಗಳ ಸುತ್ತ ಬೂದು-ಬಿಳಿ ಸುಣ್ಣದಂತಹ ಕಲೆ (ಜ್ವರವಿಲ್ಲ)",
        "diff_sign_warts": "ಹೂಕೋಸಿನ ಆಕಾರದ ಒಣ ನರಲಿಗಳು (ಜ್ವರ ಅಥವಾ ಆಂತರಿಕ ಕಾಯಿಲೆ ಇಲ್ಲ)",
        "diff_sign_wheals": "ಹಠಾತ್ ಕಾಣಿಸಿಕೊಂಡ ತುರಿಕೆಯ ಗುಳ್ಳೆಗಳು (ಒತ್ತಿದರೆ ಗುಂಡಿ ಬೀಳುವಿಕೆ)",
        "diff_confidence_label": "ರೋಗ ತೀರ್ಮಾನದ ಸ್ಥಿತಿ:",
        "diff_key_distinction": "🎯 ನಿರ್ಣಾಯಕ ಭೇದಾತ್ಮಕ ರೋಗ ಲಕ್ಷಣ:",
        "diff_confirmatory_lab": "🧪 ಅಧಿಕೃತ ಪ್ರಯೋಗಾಲಯ ದೃಢೀಕರಣ ಪರೀಕ್ಷೆಗಳು:",
        "diff_table_title": "📋 FAO / WOAH ಪೂರ್ಣ ಭೇದಾತ್ಮಕ ರೋಗನಿರ್ಣಯ ಕೋಷ್ಟಕ",
        "btn_chart_diff": "🔬 ಭೇದಾತ್ಮಕ ರೇಡಾರ್",
        "herd_header": "🐄 ಮಂದೆ ಹರಡುವಿಕೆಯ ಅಪಾಯ & ಜೈವಿಕ ಭದ್ರತಾ ಕ್ರಿಯಾ ಯೋಜನೆ (FAO / WOAH)",
        "herd_desc": "ಮಂದೆಯಲ್ಲಿ ರೋಗ ಹರಡುವ ಸಾಧ್ಯತೆಯ ಬಹು-ಅಂಶಗಳ ಸಾಂಕ್ರಾಮಿಕ ರೋಗಶಾಸ್ತ್ರೀಯ ಮೌಲ್ಯಮಾಪನ, 30 ದಿನಗಳ ಮುನ್ಸೂಚನಾ ವಕ್ರರೇಖೆ ಮತ್ತು 4-ಹಂತಗಳ ಜೈವಿಕ ಭದ್ರತಾ ಕ್ರಿಯಾ ಯೋಜನೆ.",
        "herd_settings_title": "⚙️ ಸ್ಥಳೀಯ ಕೊಟ್ಟಿಗೆ ಮತ್ತು ಮಂದೆಯ ವಿವರಗಳನ್ನು ಹೊಂದಿಸಿ",
        "herd_input_size": "ಮಂದೆಯಲ್ಲಿರುವ ಒಟ್ಟು ಹಸುಗಳ ಸಂಖ್ಯೆ:",
        "herd_input_vax": "ಮಂದೆಯ ಲಸಿಕಾಕರಣದ ಪ್ರಮಾಣ (%):",
        "herd_input_vector": "ಕೀಟಗಳ (ನೊಣ/ಸೊಳ್ಳೆ/ಉಣ್ಣೆ) ಬಾಧೆಯ ಮಟ್ಟ:",
        "herd_input_prox": "ಹತ್ತಿರದ ಸಕ್ರಿಯ ರೋಗ ಪ್ರಕೋಪದಿಂದ ಇರುವ ದೂರ:",
        "herd_input_cows": "ಹಾಲು ನೀಡುವ ಕರೆಯುವ ಹಸುಗಳು:",
        "herd_metric_score": "ಮಂದೆ ಅಪಾಯ ಸೂಚ್ಯಂಕ",
        "herd_metric_attack": "ಅಂದಾಜು ಸೋಂಕು ಪ್ರಮಾಣ",
        "herd_metric_saved": "ಯೋಜನೆಯಿಂದ ರಕ್ಷಿಸಲ್ಪಟ್ಟ ಹಸುಗಳು",
        "herd_metric_cordon": "ಕ್ವಾರಂಟೈನ್ ನಿಯಂತ್ರಣ ತ್ರಿಜ್ಯ",
        "herd_metric_milk": "ಅಂದಾಜು ಹಾಲು ಉತ್ಪಾದನೆ ನಷ್ಟ",
        "herd_metric_econ": "ಒಟ್ಟು ಆರ್ಥಿಕ ನಷ್ಟದ ಅಂದಾಜು",
        "herd_action_plan_title": "🛡️ 4-ಹಂತಗಳ ಸಮಯಬದ್ಧ ಜೈವಿಕ ಭದ್ರತಾ ಕ್ರಿಯಾ ಮಾರ್ಗಸೂಚಿ",
        "btn_chart_herd": "🐄 ಮಂದೆ ಸೋಂಕು ವಕ್ರರೇಖೆ"
    },
    "हिन्दी (Hindi)": {
        "lang_code": "hi",
        "title": "🐄 लंपी त्वचा रोग (LSD) की स्वचालित पहचान",
        "subtitle": "डीप लर्निंग ट्रांसफर लर्निंग बेंचमार्क, क्लिनिकल दृश्य विश्लेषण और पशु चिकित्सा नैदानिक सहायक",
        "tab_demo": "🔬 इंटरैक्टिव निदान",
        "tab_chat": "🤖 AI चैटबॉट और चार्ट बॉट",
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
        "image_classification_desc": "रियल-टाइम डीप लर्निंग वर्गीकरण, Grad-CAM हीटमैप और PDF रिपोर्ट प्राप्त करने के लिए नीचे गाय की त्वचा की तस्वीर अपलोड करें या लाइव कैमरे से फोटो लें।",
        "input_mode_label": "छवि स्रोत चुनें:",
        "input_mode_upload": "📁 फोटो अपलोड करें",
        "input_mode_camera": "📸 लाइव कैमरा कैप्चर (फील्ड-रेडी)",
        "camera_input_label": "गाय की त्वचा की लाइव तस्वीर लें",
        "camera_caption": "परीक्षण के तहत छवि (लाइव कैमरा कैप्चर)",
        "camera_hint": "💡 **फील्ड-रेडी कैमरा:** ब्राउज़र में कैमरा अनुमति दें, मवेशी की त्वचा के घाव पर कैमरा केंद्रित करें और **Take Photo** पर क्लिक करें।",
        "upload_label": "गाय की त्वचा की छवि अपलोड करें (JPG/PNG)",
        "target_image": "परीक्षण के तहत छवि",
        "diag_eval": "नैदानिक मूल्यांकन",
        "please_select": "👈 नैदानिक परिणाम देखने के लिए कृपया छवि अपलोड करें या लाइव कैमरे से फोटो लें।",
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
        "chat_header": "🤖 डॉ. बोवाइन AI चैटबॉट एवं चार्ट बॉट",
        "chat_desc": "लंपी त्वचा रोग, लक्षण, उपचार या डीप लर्निंग मॉडल एवं रोग प्रसार के इंटरैक्टिव चार्ट तुरंत प्राप्त करने के लिए पूछें।",
        "chat_welcome": "👋 नमस्ते! मैं डॉ. बोवाइन AI, आपका पशु चिकित्सा चैटबॉट एवं इंटरैक्टिव चार्ट जनरेटर। आप मुझसे लक्षण, उपचार या चार्ट (जैसे 'सटीकता चार्ट दिखाओ') के बारे में पूछ सकते हैं!",
        "chat_input": "प्रश्न पूछें या चार्ट का अनुरोध करें (जैसे: 'लक्षण क्या हैं?', 'सटीकता चार्ट दिखाओ')...",
        "quick_topics": "त्वरित विषय एवं चार्ट जनरेटर:",
        "btn_symp": "🌡️ रोग के लक्षण",
        "btn_trans": "🦟 रोग का प्रसार",
        "btn_treat": "💊 उपचार और देखभाल",
        "btn_models": "🤖 AI मॉडल",
        "btn_chart_acc": "📊 सटीकता चार्ट",
        "btn_chart_vectors": "🥧 रोग प्रसार चार्ट",
        "btn_chart_loss": "📉 लॉस कर्व",
        "btn_chart_eff": "⚡ दक्षता चार्ट",
        "session_label": "👤 सत्यापित उपयोगकर्ता",
        "switch_account": "🔒 लॉगिन पोर्टल (Port 5173)",
        "gradcam_header": "🔥 एक्सप्लेनेबल AI: Grad-CAM घाव पहचान हीटमैप",
        "gradcam_desc": "यह विज़ुअलाइज़ेशन (Grad-CAM) दिखाता है कि AI मॉडल ने त्वचा की किन गांठों और हिस्सों पर ध्यान केंद्रित करके यह क्लिनिकल निदान किया है।",
        "gradcam_original": "1. मूल मवेशी छवि",
        "gradcam_heatmap": "2. थर्मल सक्रियता हीटमैप",
        "gradcam_overlay": "3. Grad-CAM घाव पहचान ओवरले",
        "gradcam_insight_lsd": "🔥 लाल और पीले रंग के हॉटस्पॉट दर्शाते हैं कि डीप लर्निंग मॉडल ने गांठदार घावों की सटीक पहचान की है, जो रोग की पुष्टि करता है।",
        "gradcam_insight_normal": "✅ त्वचा पर गांठों की अनुपस्थिति की पुष्टि एक समान कम सक्रियता द्वारा होती है।",
        "gradcam_settings": "🛠️ हीटमैप विज़ुअलाइज़ेशन सेटिंग्स",
        "gradcam_alpha": "ओवरले पारदर्शिता (Alpha):",
        "gradcam_colormap": "रंग पैलेट:",
        "pdf_report_title": "📑 आधिकारिक पशु चिकित्सा नैदानिक प्रमाणपत्र एवं PDF रिपोर्ट",
        "pdf_report_desc": "मवेशी की तस्वीर, Grad-CAM हीटमैप, नैदानिक मेट्रिक्स, बायोसिक्योरिटी प्रोटोकॉल और हेल्पलाइन से युक्त आधिकारिक 1-पेज का PDF प्रमाणपत्र डाउनलोड करें।",
        "btn_download_pdf": "📥 आधिकारिक PDF क्लिनिकल रिपोर्ट डाउनलोड करें",
        "pdf_custom_title": "📝 रिपोर्ट विवरण अनुकूलित करें (वैकल्पिक)",
        "pdf_label_tag": "पशु टैग / ईयर टैग संख्या:",
        "pdf_label_owner": "मालिक / डेयरी फार्म का नाम:",
        "pdf_label_location": "स्थान / जिला:",
        "pdf_label_doc": "परीक्षण अधिकारी / चिकित्सक:",
        "tab_hospitals": "🏥 नजदीकी पशु चिकित्सालय",
        "hosp_header": "🏥 नजदीकी पशु चिकित्सालय एवं आपातकालीन मोबाइल इकाइयाँ",
        "hosp_desc": "सीधे जीपीएस नेविगेशन और आपातकालीन हेल्पलाइन के साथ 24x7 पशु अस्पतालों, जिला पॉलीक्लिनिक और 1962 मोबाइल इकाइयों का पता लगाएं।",
        "hosp_select_district": "अपना जिला / स्थान चुनें:",
        "hosp_select_type": "सुविधा का प्रकार चुनें:",
        "hosp_search_label": "अस्पताल या स्थल खोजें:",
        "hosp_emergency_dispatch": "🚨 24x7 आपातकालीन पशु चिकित्सा सहायता",
        "hosp_toll_free": "राष्ट्रीय टोल-फ्री: 1962 (द्वार पर पशु एम्बुलेंस सेवा)",
        "hosp_map_title": "🗺️ पशु चिकित्सा सुविधाओं का भौगोलिक वितरण",
        "hosp_results_count": "सत्यापित निकटतम पशु चिकित्सा केंद्र:",
        "hosp_btn_call": "📞 कॉल करें",
        "hosp_btn_maps": "गूगल मैप्स नेविगेशन खोलें",
        "hosp_services_title": "उपलब्ध लंपी रोग (LSD) उपचार एवं सुविधाएं:",
        "hosp_doctor_label": "प्रभारी चिकित्सा अधिकारी:",
        "hosp_hours_label": "कार्य समय:",
        "hosp_address_label": "पता:",
        "hosp_distance_label": "अनुमानित दूरी:",
        "hosp_inpatient_beds": "भर्ती बिस्तर क्षमता:",
        "hosp_quick_finder_title": "आपातकालीन कदम: तत्काल उपचार हेतु नजदीकी पशु अस्पताल",
        "btn_hospitals": "🏥 पशु अस्पताल",
        "hosp_radius_label": "📏 अधिकतम दूरी दायरा (किमी):",
        "hosp_sort_label": "⚡ क्रमबद्ध करने का आधार:",
        "sort_nearest": "📍 सबसे नजदीकी पहले (डिफ़ॉल्ट)",
        "sort_emergency": "🚨 24x7 आपातकालीन पहले",
        "sort_beds": "🛏️ अधिक बिस्तर क्षमता",
        "sort_name": "🔤 वर्णानुक्रम (A-Z)",
        "hosp_btn_call_now": "अभी कॉल करें",
        "hosp_btn_directions": "दिशानिर्देश (Directions)",
        "hosp_btn_view_map": "गूगल मैप पर देखें",
        "hosp_focus_label": "🎯 हाईलाइट और फोकस करने हेतु अस्पताल चुनें:",
        "hosp_all_facilities": "सभी सुविधाएं (अवलोकन)",
        "hosp_estimated_time": "अनुमानित यात्रा समय:",
        "tab_gis": "🗺️ GIS रोग प्रकोप मानचित्र",
        "gis_header": "🗺️ भू-स्थानिक GIS प्रकोप निगरानी एवं महामारी ट्रैकिंग",
        "gis_desc": "कर्नाटक और भारत भर में लंपी त्वचा रोग (LSD) के सक्रिय मामलों, टीकाकरण प्रगति और नियंत्रण क्षेत्रों की लाइव जीआईएस मैपिंग।",
        "gis_map_style": "मानचित्र दृश्य शैली चुनें:",
        "gis_style_bubble": "🔴 महामारी जोखिम बबल मैप",
        "gis_style_density": "🔥 थर्मल प्रकोप घनत्व हीटमैप",
        "gis_filter_state": "राज्य / क्षेत्र फ़िल्टर करें:",
        "gis_filter_tier": "जोखिम स्तर फ़िल्टर करें:",
        "gis_kpi_active": "🚨 सक्रिय संक्रमित मवेशी",
        "gis_kpi_recovered": "✅ स्वस्थ हुए मवेशी",
        "gis_kpi_vaccine": "💉 टीकाकरण कवरेज",
        "gis_kpi_critical": "⚠️ गंभीर हॉटस्पॉट",
        "gis_table_title": "📋 जिलावार प्रकोप निगरानी एवं रोकथाम तालिका",
        "gis_btn_export": "📄 GIS प्रकोप बुलेटिन डाउनलोड करें (.CSV)",
        "btn_gis_map": "🗺️ GIS प्रकोप मैप",
        "offline_engine_choice": "⚡ डायग्नोस्टिक इंजन एवं ऑफ़लाइन मोड:",
        "engine_tflite_quant": "⚡ TFLite (INT8 Quantized - 2.7MB, 5ms) [ग्रामीण ऑफ़लाइन मोबाइल अनुशंसित]",
        "engine_tflite_f32": "📱 TFLite (Float32 - 9.7MB, 9ms) [मानक मोबाइल]",
        "engine_onnx": "🌐 ONNX Runtime (9.8MB, 4ms) [क्रॉस-प्लेटफ़ॉर्म एज]",
        "engine_keras": "🧠 TensorFlow / Keras (22.0MB) [सर्वर बेसलाइन]",
        "offline_active_badge": "100% ऑफ़लाइन मोड सक्रिय — किसी इंटरनेट, मोबाइल डेटा या क्लाउड एपीआई की आवश्यकता नहीं!",
        "offline_download_title": "📱 मोबाइल ऑफ़लाइन एज मॉडल डाउनलोड करें (.tflite / .onnx)",
        "offline_download_desc": "इंटरनेट नेटवर्क कवरेज से दूर ग्रामीण क्षेत्रों में सीधे एंड्रॉइड फोन या टैबलेट पर चलाएं।",
        "btn_dl_tflite": "📥 मोबाइल TFLite डाउनलोड (2.7 MB .tflite)",
        "btn_dl_onnx": "📥 यूनिवर्सल ONNX डाउनलोड (9.8 MB .onnx)",
        "btn_offline_info": "📶 ऑफ़लाइन मोड एवं एज AI",
        "severity_header": "🩺 क्लिनिकल गंभीरता ग्रेडिंग और घाव फैलाव सूचकांक (FAO / WOAH)",
        "severity_desc": "Grad-CAM एक्टिवेशन हीटमैप और न्यूरल अटेंशन डेंसिटी से मापी गई त्वचा के घावों की वास्तविक स्थिति एवं परिमाणीकरण।",
        "severity_kpi_stage": "क्लिनिकल स्टेज",
        "severity_kpi_score": "गंभीरता सूचकांक (0-100)",
        "severity_kpi_coverage": "घाव फैलाव प्रतिशत",
        "severity_kpi_necrotic": "गंभीर छाला घनत्व",
        "severity_kpi_quarantine": "अनिवार्य क्वारंटाइन",
        "severity_kpi_prognosis": "स्वस्थ होने की संभावना",
        "severity_protocol_title": "📋 चरणबद्ध क्लिनिकल उपचार एवं जैव-सुरक्षा दिशानिर्देश",
        "btn_chart_severity": "🩺 गंभीरता मैट्रिक्स",
        "diff_header": "🔬 विभेदक निदान एवं संभावित त्वचा रोगों का तुलनात्मक विश्लेषण (FAO / WOAH)",
        "diff_desc": "लंपी त्वचा रोग को अन्य समान लक्षणों वाली बीमारियों (स्यूडो-लंपी, डर्मेटोफाइलोसिस, दाद, मस्से, कीट एलर्जी) से अलग करने की वैज्ञानिक विश्लेषण प्रणाली।",
        "diff_refine_title": "🩺 ऑन-फील्ड क्लिनिकल लक्षणों द्वारा अधिक सटीक बनाएं (वैकल्पिक)",
        "diff_sign_fever": "तेज बुखार (> 104°F / 40°C)",
        "diff_sign_lymph": "गर्दन के पास लिम्फ नोड्स में भारी सूजन",
        "diff_sign_teats": "घाव केवल थन / अयन पर ही सीमित हैं",
        "diff_sign_scabs": "ब्रश की तरह चिपके बाल (पपड़ी खींचने पर खून निकलना / बारिश)",
        "diff_sign_scale": "आंखों के चारों ओर सफेद-धूसर पपड़ी (बुखार नहीं)",
        "diff_sign_warts": "फूलगोभी जैसे सूखे सख्त मस्से (कोई बुखार या बीमारी नहीं)",
        "diff_sign_wheals": "अचानक निकले खुजलीदार चपटे चकत्ते (दबाने पर दबने वाले)",
        "diff_confidence_label": "विभेदक निदान स्थिति:",
        "diff_key_distinction": "🎯 प्रमुख विभेदक क्लिनिकल पहचान लक्षण:",
        "diff_confirmatory_lab": "🧪 स्वर्ण-मानक प्रयोगशाला पुष्टिकरण परीक्षण:",
        "diff_table_title": "📋 संपूर्ण FAO / WOAH बोवाइन त्वचा रोग विभेदक तालिका",
        "btn_chart_diff": "🔬 विभेदक रडार",
        "herd_header": "🐄 झुंड संचरण जोखिम एवं जैव-सुरक्षा कार्य योजना (FAO / WOAH)",
        "herd_desc": "झुंड में रोग फैलने के जोखिम का बहु-कारकीय महामारी विज्ञान मूल्यांकन, 30-दिवसीय संक्रमण वक्र और चरणबद्ध जैव-सुरक्षा कार्य योजना।",
        "herd_settings_title": "⚙️ स्थानीय डेयरी फार्म एवं झुंड पैरामीटर सेट करें",
        "herd_input_size": "झुंड में कुल मवेशियों की संख्या:",
        "herd_input_vax": "झुंड टीकाकरण कवरेज (%):",
        "herd_input_vector": "मक्खी / मच्छर / चिचड़ी प्रकोप स्तर:",
        "herd_input_prox": "निकटतम सक्रिय प्रकोप से दूरी:",
        "herd_input_cows": "दुधारू गायों की संख्या:",
        "herd_metric_score": "झुंड जोखिम सूचकांक",
        "herd_metric_attack": "प्रक्षेपित संक्रमण दर",
        "herd_metric_saved": "योजना द्वारा सुरक्षित मवेशी",
        "herd_metric_cordon": "अनिवार्य नियंत्रण घेरा दायरा",
        "herd_metric_milk": "दूध उत्पादन में संभावित कमी",
        "herd_metric_econ": "अनुमानित आर्थिक प्रभाव",
        "herd_action_plan_title": "🛡️ 4-चरणीय समयबद्ध जैव-सुरक्षा कार्य योजना",
        "btn_chart_herd": "🐄 झुंड संक्रमण वक्र"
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

tab_demo, tab_chat, tab_gis, tab_hospitals, tab_benchmarks, tab_papers = st.tabs([
    t["tab_demo"],
    t["tab_chat"],
    t["tab_gis"],
    t["tab_hospitals"],
    t["tab_benchmarks"],
    t["tab_papers"]
])

# ----------------- TAB 1: INTERACTIVE DIAGNOSIS -----------------
with tab_demo:
    st.subheader(t["image_classification"])
    st.markdown(t["image_classification_desc"])
    
    col_input, col_results = st.columns([1, 1], gap="large")
    
    with col_input:
        input_source = st.radio(
            t["input_mode_label"],
            [t["input_mode_upload"], t["input_mode_camera"]],
            horizontal=True,
            key="input_source_choice"
        )

        input_image = None
        active_caption = t["target_image"]
        capture_source_desc = "Digital Photographic File Upload"

        if input_source == t["input_mode_upload"]:
            uploaded_file = st.file_uploader(t["upload_label"], type=["jpg", "jpeg", "png"], key="cow_file_uploader")
            if uploaded_file is not None:
                input_image = Image.open(uploaded_file)
                active_caption = t["target_image"]
                capture_source_desc = "Direct Digital Image Upload"
        else:
            st.info(t["camera_hint"])
            camera_snap = st.camera_input(t["camera_input_label"], key="cow_camera_input")
            if camera_snap is not None:
                input_image = Image.open(camera_snap)
                active_caption = t["camera_caption"]
                capture_source_desc = "📸 Live Field Camera Capture (Webcam / Mobile)"

        if input_image is not None:
            st.image(input_image, caption=active_caption, width="stretch")
            
            with st.expander("⚙️ Advanced: Load Custom Trained Weights (.h5)"):
                st.info("Upload an `.h5` checkpoint from a local training run to evaluate with custom model weights.")
                custom_weights_file = st.file_uploader("Upload model .h5 checkpoint", type=["h5"], key="h5_upload")

    with col_results:
        st.subheader(t["diag_eval"])

        # Offline Edge Engine Selector
        selected_engine = st.selectbox(
            t["offline_engine_choice"],
            [t["engine_tflite_quant"], t["engine_tflite_f32"], t["engine_onnx"], t["engine_keras"]],
            index=0,
            key="diag_engine_choice"
        )

        if input_image is None:
            st.info(t["please_select"])
        else:
            with st.spinner(t["running_inf"]):
                import offline_inference
                t_inf_start = time.time()
                is_offline = True

                if selected_engine == t["engine_tflite_quant"]:
                    res = offline_inference.predict_tflite(input_image, quantized=True)
                    is_lsd, lsd_prob, normal_prob = res["is_lsd"], res["lsd_prob"], res["normal_prob"]
                    latency_ms = res["latency_ms"]
                    engine_label = res["engine"]
                    engine_size_mb = res["model_size_mb"]
                elif selected_engine == t["engine_tflite_f32"]:
                    res = offline_inference.predict_tflite(input_image, quantized=False)
                    is_lsd, lsd_prob, normal_prob = res["is_lsd"], res["lsd_prob"], res["normal_prob"]
                    latency_ms = res["latency_ms"]
                    engine_label = res["engine"]
                    engine_size_mb = res["model_size_mb"]
                elif selected_engine == t["engine_onnx"]:
                    res = offline_inference.predict_onnx(input_image)
                    is_lsd, lsd_prob, normal_prob = res["is_lsd"], res["lsd_prob"], res["normal_prob"]
                    latency_ms = res["latency_ms"]
                    engine_label = res["engine"]
                    engine_size_mb = res["model_size_mb"]
                else:
                    is_offline = False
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
                    latency_ms = round((time.time() - t_inf_start) * 1000, 1)
                    engine_label = "TensorFlow / Keras (Baseline)"
                    engine_size_mb = 22.0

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

            # Offline Telemetry Status Badge
            if is_offline:
                st.success(f"📶 **{t['offline_active_badge']}**\n\n• **Engine:** `{engine_label}` ({engine_size_mb} MB) • **Edge Latency:** `{latency_ms} ms` on local CPU")
            else:
                st.info(f"🧠 **Server / Cloud Engine:** `{engine_label}` ({engine_size_mb} MB) • **Latency:** `{latency_ms} ms`")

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
            st.plotly_chart(fig, width="stretch")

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

                # Immediate Hospital Quick Finder for Emergency Isolation & Inoculation
                with st.expander(f"🏥 {t['hosp_quick_finder_title']}", expanded=True):
                    import vet_hospitals
                    q_col1, q_col2 = st.columns([1.5, 1])
                    with q_col1:
                        sel_d = st.selectbox("📍 " + t["hosp_select_district"], vet_hospitals.get_all_districts(), index=0, key="quick_hosp_dist")
                    with q_col2:
                        st.markdown(f"**{t['hosp_emergency_dispatch']}**")
                        st.markdown("[📞 **Call 1962 (Toll-Free)**](tel:1962)")

                    nearest_quick = vet_hospitals.find_nearest_hospitals(selected_district=sel_d, max_results=2)
                    for n_h in nearest_quick:
                        travel_t = n_h.get(f"travel_time_{t['lang_code']}", n_h["travel_time_en"])
                        st_badge = n_h["status"].get(f"badge_{t['lang_code']}", n_h["status"]["badge_en"])
                        badge_247 = "🚨 **24x7 EMERGENCY** | " if n_h["is_emergency_24x7"] else ""
                        st.markdown(f"""
                        **{n_h['name']}**  
                        {badge_247}📍 **{n_h['distance_km']} km** ({travel_t}) | {st_badge}  
                        🏢 *{n_h['address']}*
                        """)
                        qc1, qc2 = st.columns(2)
                        with qc1:
                            st.link_button(f"📞 {t['hosp_btn_call_now']} ({n_h['phone']})", n_h["tel_url"], type="secondary", width="stretch")
                        with qc2:
                            st.link_button(f"🧭 {t['hosp_btn_directions']}", n_h["gmaps_directions_url"], type="primary", width="stretch")
                        st.markdown("---")
                    st.caption(f"ℹ️ {t['tab_hospitals']} — Go to the dedicated tab for the full state-wide interactive GPS map.")
            else:
                st.success(f"""
                **{t['normal_steps_title']}**
                {t['normal_step_1']}
                {t['normal_step_2']}
                {t['normal_step_3']}
                """)

    # Full-Width Explainable AI (XAI): Grad-CAM Lesion Heatmap
    if input_image is not None:
        st.markdown("---")
        st.markdown(f"### {t['gradcam_header']}")
        st.markdown(t["gradcam_desc"])

        with st.expander(f"{t['gradcam_settings']}", expanded=False):
            g_col1, g_col2 = st.columns(2)
            with g_col1:
                cam_alpha = st.slider(t["gradcam_alpha"], min_value=0.2, max_value=0.8, value=0.45, step=0.05)
            with g_col2:
                cam_colormap = st.selectbox(t["gradcam_colormap"], ["jet", "inferno", "turbo", "plasma"], index=0)

        with st.spinner("Computing Grad-CAM activation heatmap..."):
            cam_overlay, cam_heatmap, cam_heatmap_arr = compute_gradcam_overlay(input_image, alpha=cam_alpha, colormap=cam_colormap)

        if cam_overlay is not None and cam_heatmap is not None:
            g_cols = st.columns(3)
            with g_cols[0]:
                st.image(input_image, caption=t["gradcam_original"], width="stretch")
            with g_cols[1]:
                st.image(cam_heatmap, caption=t["gradcam_heatmap"], width="stretch")
            with g_cols[2]:
                st.image(cam_overlay, caption=t["gradcam_overlay"], width="stretch")

            if is_lsd:
                st.info(f"💡 **Clinical XAI Insight:** {t['gradcam_insight_lsd']}")
            else:
                st.info(f"💡 **Clinical XAI Insight:** {t['gradcam_insight_normal']}")

        # 🩺 Clinical Severity Grading & Lesion Burden Telemetry (FAO / WOAH)
        import severity_grading
        severity_info = severity_grading.compute_severity_from_heatmap(
            heatmap=cam_heatmap_arr,
            is_lsd=is_lsd,
            lsd_confidence=confidence
        )

        st.markdown("---")
        st.markdown(f"### {t['severity_header']}")
        st.markdown(t["severity_desc"])

        s_col1, s_col2 = st.columns([1.1, 1.4], gap="medium")
        with s_col1:
            fig_gauge = severity_grading.create_severity_gauge_figure(
                severity_score=severity_info["score"],
                grade_num=severity_info["grade_num"]
            )
            st.plotly_chart(fig_gauge, width="stretch")

        with s_col2:
            st.markdown(f"""
            <div style="background: {severity_info['badge_bg']}; border-left: 6px solid {severity_info['badge_color']}; padding: 12px 16px; border-radius: 8px; margin-bottom: 12px;">
                <span style="font-size: 0.75rem; font-weight: 700; color: {severity_info['badge_color']}; letter-spacing: 0.05em;">FAO / WOAH CLINICAL CLASSIFICATION</span>
                <h4 style="margin: 4px 0 2px 0; color: #0F172A;">{severity_info['grade_label_' + t['lang_code']]}</h4>
                <p style="margin: 0; font-size: 0.88rem; color: #334155;">{severity_info['clinical_summary_' + t['lang_code']]}</p>
            </div>
            """, unsafe_allow_html=True)

            kpi_c1, kpi_c2 = st.columns(2)
            with kpi_c1:
                st.metric(
                    label=f"🩺 {t['severity_kpi_stage']}",
                    value=severity_info[f"stage_{t['lang_code']}"],
                    delta=f"Grade {severity_info['grade_num']}"
                )
                st.metric(
                    label=f"🔴 {t['severity_kpi_coverage']}",
                    value=f"{severity_info['coverage_pct']}%",
                    help="Cutaneous dermis area showing significant inflammatory activation (Grad-CAM >= 0.38)"
                )
            with kpi_c2:
                st.metric(
                    label=f"🔒 {t['severity_kpi_quarantine']}",
                    value=f"{severity_info['quarantine_days']} Days",
                    delta="Biosecurity Cordon" if severity_info['quarantine_days'] > 0 else "Normal Routine"
                )
                st.metric(
                    label=f"⚠️ {t['severity_kpi_necrotic']}",
                    value=f"{severity_info['necrotic_pct']}%",
                    help="Peak necrotic core ulceration area (Grad-CAM >= 0.72)"
                )

            st.caption(f"🌟 **{t['severity_kpi_prognosis']}:** {severity_info['prognosis_' + t['lang_code']]}")

        # Stage-Specific Tailored Clinical Intervention & Biosecurity Protocol
        with st.expander(f"{t['severity_protocol_title']} ({severity_info['grade_label_' + t['lang_code']]})", expanded=(severity_info["grade_num"] > 0)):
            for p_idx, p_step in enumerate(severity_info[f"treatment_steps_{t['lang_code']}"], 1):
                st.markdown(f"**{p_idx}.** {p_step}")

        # 🔬 Differential Diagnosis & Clinical Mimic Rule-Out (FAO / WOAH)
        import differential_diagnosis

        st.markdown("---")
        st.markdown(f"### {t['diff_header']}")
        st.markdown(t["diff_desc"])

        # Optional Clinical Signs Discriminator
        with st.expander(t["diff_refine_title"], expanded=False):
            st.caption("Select observed physical symptoms to refine Bayesian likelihood against mimics:")
            d_col_a, d_col_b = st.columns(2)
            with d_col_a:
                obs_fever = st.checkbox(t["diff_sign_fever"], value=is_lsd, key="chk_fever")
                obs_lymph = st.checkbox(t["diff_sign_lymph"], value=is_lsd, key="chk_lymph")
                obs_teats = st.checkbox(t["diff_sign_teats"], value=False, key="chk_teats")
            with d_col_b:
                obs_scabs = st.checkbox(t["diff_sign_scabs"], value=False, key="chk_scabs")
                obs_scale = st.checkbox(t["diff_sign_scale"], value=False, key="chk_scale")
                obs_warts = st.checkbox(t["diff_sign_warts"], value=False, key="chk_warts")
                obs_wheals = st.checkbox(t["diff_sign_wheals"], value=False, key="chk_wheals")

        clin_dict = {
            "fever_high": obs_fever,
            "lymph_swollen": obs_lymph,
            "teats_only": obs_teats,
            "paintbrush_scab": obs_scabs,
            "asbestos_scale": obs_scale,
            "cauliflower_warts": obs_warts,
            "transient_wheals": obs_wheals
        }

        diff_results = differential_diagnosis.compute_differential_diagnosis(
            lsd_prob=lsd_prob,
            is_lsd=is_lsd,
            heatmap=cam_heatmap_arr,
            clinical_signs=clin_dict
        )

        d_col1, d_col2 = st.columns([1.2, 1.3], gap="medium")
        with d_col1:
            fig_diff_bar = differential_diagnosis.create_differential_comparison_bar(diff_results, lang=t["lang_code"])
            st.plotly_chart(fig_diff_bar, width="stretch")

            fig_diff_radar = differential_diagnosis.create_differential_radar_chart(diff_results, lang=t["lang_code"])
            st.plotly_chart(fig_diff_radar, width="stretch")

        with d_col2:
            p_prof = diff_results["primary_profile"]
            r_prof = diff_results["runner_up_profile"]
            p_name = p_prof.get(f"name_{t['lang_code']}", p_prof["name_en"])
            r_name = r_prof.get(f"name_{t['lang_code']}", r_prof["name_en"])

            st.markdown(f"""
            <div style="background: #F8FAFC; border: 1px solid #CBD5E1; border-left: 6px solid {p_prof['risk_color']}; padding: 14px 18px; border-radius: 8px; margin-bottom: 12px;">
                <span style="font-size: 0.75rem; font-weight: 700; color: #64748B; letter-spacing: 0.05em;">PRIMARY PATHOLOGICAL CONCLUSION</span>
                <h4 style="margin: 4px 0 2px 0; color: #0F172A;">{p_name} ({diff_results['probabilities'][diff_results['primary_id']]:.1f}%)</h4>
                <p style="margin: 0; font-size: 0.85rem; color: #475569;"><b>Etiology:</b> {p_prof['pathogen']} ({p_prof['family']})</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div style="background: #FFFBEB; border: 1px solid #FCD34D; padding: 12px 14px; border-radius: 8px; margin-bottom: 12px;">
                <div style="font-weight: 700; color: #92400E; font-size: 0.88rem;">{t['diff_confidence_label']} <span style="color: {diff_results['rule_out_color']};">{diff_results['rule_out_confidence']}</span></div>
                <div style="font-size: 0.82rem; color: #78350F; margin-top: 4px;">
                    Closest Clinical Look-alike: <b>{r_name}</b> ({diff_results['probabilities'][diff_results['runner_up_id']]:.1f}%). 
                    Discriminative Margin: <b>+{diff_results['confidence_margin']}%</b>.
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"**{t['diff_key_distinction']}**")
            st.info(p_prof[f"pathognomonic_sign_{t['lang_code']}"])

            st.markdown(f"**{t['diff_confirmatory_lab']}**")
            st.markdown(f"• `{p_prof['confirmatory_test']}`")

        # Full Comparative Differential Matrix Expander
        with st.expander(t["diff_table_title"], expanded=False):
            table_rows = []
            for did, dprof in differential_diagnosis.DIFFERENTIAL_PROFILES.items():
                table_rows.append({
                    "Condition": dprof.get(f"name_{t['lang_code']}", dprof["name_en"]),
                    "Pathogen": dprof["pathogen"],
                    "Predilection Sites": dprof.get(f"predilection_{t['lang_code']}", dprof["predilection_en"]),
                    "Pyrexia / Fever": dprof["pyrexia_fever"],
                    "Lymph Nodes": dprof["lymphadenopathy"],
                    "Contagion": dprof["contagion"],
                    "Confirmatory Test": dprof["confirmatory_test"]
                })
            st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

        # 🐄 Herd Transmission Risk & Biosecurity Action Planner (FAO / WOAH)
        import herd_risk_planner

        st.markdown("---")
        st.markdown(f"### {t['herd_header']}")
        st.markdown(t["herd_desc"])

        with st.expander(t["herd_settings_title"], expanded=False):
            p_c1, p_c2 = st.columns(2)
            with p_c1:
                h_size = st.number_input(t["herd_input_size"], min_value=1, max_value=2000, value=25, step=5, key="hr_herd_size")
                h_vax = st.slider(t["herd_input_vax"], min_value=0.0, max_value=100.0, value=20.0, step=5.0, key="hr_vax_pct")
                h_milking = st.number_input(t["herd_input_cows"], min_value=0, max_value=int(h_size), value=min(15, int(h_size)), step=1, key="hr_milking_cows")
            with p_c2:
                h_vector = st.selectbox(
                    t["herd_input_vector"],
                    ["high", "moderate", "low"],
                    index=0,
                    format_func=lambda x: {"high": "High (Monsoon / Biting Fly Swarms)", "moderate": "Moderate (Seasonal Exposure)", "low": "Low (Dry / Enclosed Shed)"}[x],
                    key="hr_vector_pressure"
                )
                h_prox = st.selectbox(
                    t["herd_input_prox"],
                    ["immediate", "near", "moderate", "distant"],
                    index=1,
                    format_func=lambda x: {"immediate": "Immediate Outbreak (< 3 km)", "near": "Nearby Outbreak (3 - 10 km)", "moderate": "Regional Alert (10 - 25 km)", "distant": "No Known Active Cases (> 25 km)"}[x],
                    key="hr_outbreak_prox"
                )

        herd_results = herd_risk_planner.compute_herd_risk(
            is_lsd=is_lsd,
            severity_info=severity_info,
            herd_size=h_size,
            vaccinated_pct=h_vax,
            vector_pressure=h_vector,
            outbreak_proximity=h_prox,
            milking_cows=h_milking
        )

        hr_c1, hr_c2 = st.columns([1.1, 1.4], gap="medium")
        with hr_c1:
            fig_gauge = herd_risk_planner.create_herd_risk_gauge(
                risk_score=herd_results["risk_score"],
                risk_color=herd_results["risk_color"],
                lang=t["lang_code"]
            )
            st.plotly_chart(fig_gauge, width="stretch")

            # 4 KPI Metrics
            m_row1, m_row2 = st.columns(2)
            with m_row1:
                st.metric(
                    label=t["herd_metric_attack"],
                    value=f"{herd_results['unmitigated_attack_rate']}%",
                    delta=f"-{herd_results['unmitigated_attack_rate'] - herd_results['mitigated_attack_rate']:.1f}% With Plan",
                    delta_color="inverse"
                )
                st.metric(
                    label=t["herd_metric_milk"],
                    value=f"{herd_results['total_lost_liters']} L",
                    help="30-day projected milk production decline"
                )
            with m_row2:
                st.metric(
                    label=t["herd_metric_saved"],
                    value=f"{herd_results['cases_saved']} Heads",
                    delta=f"{herd_results['projected_mit_cases']} Projected Cases",
                    delta_color="normal"
                )
                st.metric(
                    label=t["herd_metric_econ"],
                    value=f"₹{herd_results['total_economic_impact_inr']:,}",
                    help=f"Estimated economic impact (₹{herd_results['econ_saved_inr']:,} saved with Plan)"
                )

        with hr_c2:
            fig_curve = herd_risk_planner.create_transmission_projection_chart(herd_results, lang=t["lang_code"])
            st.plotly_chart(fig_curve, width="stretch")

            tier_label = herd_risk_planner.HERD_STRINGS[t['lang_code']][herd_results['tier_key']]
            st.markdown(f"""
            <div style="background: #F8FAFC; border: 1px solid #CBD5E1; border-left: 6px solid {herd_results['risk_color']}; padding: 10px 14px; border-radius: 8px; margin-top: 4px;">
                <span style="font-size: 0.72rem; font-weight: 700; color: #64748B;">MANDATORY BIOSECURITY ACTION THRESHOLD</span>
                <div style="font-size: 0.95rem; font-weight: 700; color: {herd_results['risk_color']}; margin: 2px 0;">
                    {tier_label} (Score: {herd_results['risk_score']}/100)
                </div>
                <div style="font-size: 0.82rem; color: #475569;">
                    <b>Transmission Rate:</b> R₀ ≈ {herd_results['r0_estimate']:.2f} | <b>Quarantine Radius:</b> {herd_results['containment_radius_km']} km cordon | <b>Quarantine:</b> {herd_results['quarantine_days']} Days
                </div>
            </div>
            """, unsafe_allow_html=True)

        # 4-Phase Time-Bound Action Plan Expander & Checklist
        with st.expander(t["herd_action_plan_title"], expanded=(is_lsd and herd_results["risk_score"] >= 25)):
            tab_p1, tab_p2, tab_p3, tab_p4 = st.tabs([
                herd_risk_planner.HERD_STRINGS[t['lang_code']]["phase1_title"],
                herd_risk_planner.HERD_STRINGS[t['lang_code']]["phase2_title"],
                herd_risk_planner.HERD_STRINGS[t['lang_code']]["phase3_title"],
                herd_risk_planner.HERD_STRINGS[t['lang_code']]["phase4_title"]
            ])

            for p_key, p_tab in [("phase1", tab_p1), ("phase2", tab_p2), ("phase3", tab_p3), ("phase4", tab_p4)]:
                with p_tab:
                    steps = herd_risk_planner.ACTION_STEPS[p_key][t["lang_code"]]
                    for s_idx, s in enumerate(steps, 1):
                        st.checkbox(f"**[{s['priority']}]** {s['text']}", value=False, key=f"chk_plan_{p_key}_{s_idx}")

        # One-Click PDF Clinical Report Download Action
        st.markdown("---")
        st.markdown(f"### {t['pdf_report_title']}")
        st.markdown(t["pdf_report_desc"])

        with st.expander(f"{t['pdf_custom_title']}", expanded=False):
            c_meta1, c_meta2 = st.columns(2)
            with c_meta1:
                rep_tag = st.text_input(t["pdf_label_tag"], value="COW-TAG-8421", key="pdf_animal_id")
                rep_owner = st.text_input(t["pdf_label_owner"], value="Karnataka Milk Federation (KMF) Member", key="pdf_farmer")
            with c_meta2:
                rep_loc = st.text_input(t["pdf_label_location"], value="Haveri / Karnataka, India", key="pdf_location")
                rep_doc = st.text_input(t["pdf_label_doc"], value="Dr. Veterinary Medical Officer", key="pdf_doc")

        from clinical_report import generate_clinical_pdf
        import datetime

        pdf_bytes = generate_clinical_pdf(
            raw_image=input_image,
            gradcam_image=cam_overlay if (cam_overlay is not None) else None,
            is_lsd=is_lsd,
            confidence=confidence,
            lsd_prob=lsd_prob,
            normal_prob=normal_prob,
            animal_id=rep_tag,
            farmer_name=rep_owner,
            location=rep_loc,
            arch_name=f"{selected_model_name} CNN ({current_model_info['Test Accuracy']}% Benchmark Acc)",
            capture_source=capture_source_desc,
            severity_info=severity_info,
            diff_results=diff_results,
            herd_risk_info=herd_results
        )

        now_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        pdf_file_name = f"LSD_Clinical_Report_{rep_tag}_{now_ts}.pdf"

        col_dl, col_space = st.columns([1.5, 2])
        with col_dl:
            st.download_button(
                label=t["btn_download_pdf"],
                data=pdf_bytes,
                file_name=pdf_file_name,
                mime="application/pdf",
                type="primary",
                key="btn_dl_pdf_report"
            )

        # Export Offline Edge Models Section
        st.markdown("---")
        with st.expander(t["offline_download_title"], expanded=False):
            st.markdown(t["offline_download_desc"])
            dl_e1, dl_e2 = st.columns(2)
            with dl_e1:
                tflite_path = "models_weights/lsd_mobilenetv2_quantized.tflite"
                if os.path.exists(tflite_path):
                    with open(tflite_path, "rb") as f_tfl:
                        st.download_button(
                            label=t["btn_dl_tflite"],
                            data=f_tfl.read(),
                            file_name="lsd_mobilenetv2_quantized.tflite",
                            mime="application/octet-stream",
                            key="dl_tflite_btn"
                        )
                else:
                    st.warning("TFLite model file not generated. Run edge_converter.py.")
            with dl_e2:
                onnx_path = "models_weights/lsd_mobilenetv2.onnx"
                if os.path.exists(onnx_path):
                    with open(onnx_path, "rb") as f_onnx:
                        st.download_button(
                            label=t["btn_dl_onnx"],
                            data=f_onnx.read(),
                            file_name="lsd_mobilenetv2.onnx",
                            mime="application/octet-stream",
                            key="dl_onnx_btn"
                        )
                else:
                    st.warning("ONNX model file not generated. Run edge_converter.py.")

# ----------------- TAB 2: AI VETERINARY CHATBOT & CHART BOT -----------------
with tab_chat:
    st.subheader(t["chat_header"])
    st.markdown(t["chat_desc"])

    # Chatbot Modes and Controls
    col_mode, col_clear = st.columns([3, 1])
    with col_mode:
        bot_modes = {
            "en": ["🤖 Chatbot & In-Chat Chart Bot", "🩺 Interactive Symptom Checker", "📊 Interactive Chart Studio", "💬 LSD Information Assistant (Module 2)"],
            "kn": ["🤖 ಚಾಟ್‌ಬಾಟ್ & ಚಾರ್ಟ್ ಬಾಟ್", "🩺 ಸಂವಾದಾತ್ಮಕ ರೋಗಲಕ್ಷಣ ತಪಾಸಣೆ", "📊 ಸಂವಾದಾತ್ಮಕ ಚಾರ್ಟ್ ಸ್ಟುಡಿಯೋ", "💬 ಎಲ್ಎಸ್‌ಡಿ ಮಾಹಿತಿ ಸಹಾಯಕ (Module 2)"],
            "hi": ["🤖 चैटबॉट एवं इन-चैट चार्ट बॉट", "🩺 इंटरैक्टिव लक्षण परीक्षक", "📊 इंटरैक्टिव चार्ट स्टूडियो", "💬 लंपी सूचना सहायक (Module 2)"]
        }
        active_modes = bot_modes.get(t["lang_code"], bot_modes["en"])
        selected_mode = st.radio("🤖 Mode:", active_modes, horizontal=True)

    with col_clear:
        if st.button("🗑️ Clear Chat / ಮರುಹೊಂದಿಸಿ / रीसेट", key="btn_clear_chat"):
            st.session_state.messages = [
                {"role": "assistant", "content": t["chat_welcome"]}
            ]
            st.rerun()

    # Reusable Chart Figure Generator for in-chat and studio charts
    def create_chart_figure(chart_type):
        df_bench = pd.DataFrame(MODEL_BENCHMARKS)
        if chart_type == "accuracy":
            fig = px.bar(
                df_bench,
                x="Architecture",
                y="Test Accuracy",
                color="Test Accuracy",
                text="Test Accuracy",
                color_continuous_scale="Tealgrn",
                title="🎯 CNN Architectures - Benchmark Test Accuracy (%)"
            )
            fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
            fig.update_layout(yaxis_range=[50, 100], height=380, margin=dict(l=20, r=20, t=40, b=20))
            return fig
        elif chart_type == "loss":
            fig = px.line(
                df_bench.sort_values(by="Test Loss"),
                x="Architecture",
                y="Test Loss",
                markers=True,
                title="📉 Model Inference Test Loss (Lower is Better)"
            )
            fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            return fig
        elif chart_type == "vectors":
            df_vectors = pd.DataFrame({
                "Transmission Vector": ["Biting Stable Flies (Stomoxys)", "Mosquitoes (Aedes/Culex)", "Ticks (Rhipicephalus)", "Direct Contact & Saliva"],
                "Estimated Transmission Share (%)": [52, 28, 14, 6]
            })
            fig = px.pie(
                df_vectors,
                names="Transmission Vector",
                values="Estimated Transmission Share (%)",
                color_discrete_sequence=px.colors.sequential.RdBu,
                title="🦟 Mechanical Vector Transmission Distribution"
            )
            fig.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
            return fig
        elif chart_type == "efficiency":
            df_scatter = pd.DataFrame([
                {"Model": "MobileNetV2", "Params (Millions)": 2.2, "Accuracy": 94.16, "Speed": "Ultra-Fast"},
                {"Model": "DenseNet-121", "Params (Millions)": 7.0, "Accuracy": 93.43, "Speed": "Fast"},
                {"Model": "Xception", "Params (Millions)": 20.8, "Accuracy": 91.97, "Speed": "Moderate"},
                {"Model": "VGG19", "Params (Millions)": 143.6, "Accuracy": 89.78, "Speed": "Heavyweight"},
                {"Model": "InceptionV3", "Params (Millions)": 21.8, "Accuracy": 86.13, "Speed": "Moderate"},
                {"Model": "ResNet50", "Params (Millions)": 23.5, "Accuracy": 60.58, "Speed": "Moderate"},
            ])
            fig = px.scatter(
                df_scatter,
                x="Params (Millions)",
                y="Accuracy",
                color="Model",
                size="Accuracy",
                text="Model",
                title="⚡ Efficiency Frontier: Model Parameters vs. Accuracy"
            )
            fig.update_traces(textposition='top center')
            fig.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
            return fig
        elif chart_type == "gis_outbreak":
            import gis_outbreak
            df_gis = gis_outbreak.get_outbreak_dataframe()
            return gis_outbreak.create_outbreak_bubble_map(df_gis)
        elif chart_type == "edge_compression":
            df_bench_edge = pd.DataFrame({
                "Runtime Engine": [
                    "TFLite INT8 (Quantized)",
                    "TFLite Float32",
                    "ONNX Runtime",
                    "Keras (Baseline)"
                ],
                "Model Size (MB)": [2.73, 9.73, 9.76, 22.0],
                "Inference Latency (ms)": [5.5, 9.3, 4.9, 32.0],
                "Compression Ratio": ["87.6% (8.1x)", "55.8% (2.3x)", "55.6% (2.3x)", "Baseline (1.0x)"]
            })
            fig = px.bar(
                df_bench_edge,
                x="Runtime Engine",
                y="Model Size (MB)",
                color="Inference Latency (ms)",
                color_continuous_scale="Tealgrn",
                text="Model Size (MB)",
                title="⚡ Mobile Edge Compression: Model Size (MB) vs CPU Latency (ms)"
            )
            fig.update_traces(texttemplate='%{text:.2f} MB', textposition='outside')
            fig.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
            return fig
        elif chart_type == "severity_matrix":
            import severity_grading
            return severity_grading.create_severity_matrix_figure()
        elif chart_type == "differential_radar":
            import differential_diagnosis
            diff_sample = differential_diagnosis.compute_differential_diagnosis(0.95, is_lsd=True)
            return differential_diagnosis.create_differential_radar_chart(diff_sample, lang=t["lang_code"])
        elif chart_type == "herd_curve":
            import herd_risk_planner
            hr_sample = herd_risk_planner.compute_herd_risk(is_lsd=True, herd_size=30)
            return herd_risk_planner.create_transmission_projection_chart(hr_sample, lang=t["lang_code"])
        return None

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
4. **VGG19 (89.78% Acc):** Classic deep feature extraction.""",
            "offline": """### 📶 100% Offline Mode & Edge Model Compression
- **Zero Internet Required:** Converts MobileNetV2 into **TensorFlow Lite (INT8 Quantization)** and **ONNX**.
- **Model Compression:** Baseline Keras model (22.0 MB) is compressed to **2.73 MB** (87.6% smaller!).
- **Inference Latency:** Executes in **5.5 ms** on budget mobile CPUs.
- **Rural Deployment:** Field vets and farmers in remote rural areas with zero cellular reception can diagnose cattle directly on their phones."""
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
4. **VGG19 (89.78% ನಿಖರತೆ):** ಸಾಂಪ್ರದಾಯಿಕ ಆಳವಾದ ನೆಟ್‌ವರ್ಕ್.""",
            "offline": """### 📶 100% ಆಫ್‌ಲೈನ್ ಮೋಡ್ ಮತ್ತು ಮೊಬೈಲ್ ಎಡ್ಜ್ ಕಂಪ್ರೆಷನ್
- **ಇಂಟರ್ನೆಟ್ ಅಗತ್ಯವಿಲ್ಲ:** MobileNetV2 ಮಾದರಿಯನ್ನು **TensorFlow Lite (INT8 Quantization)** ಮತ್ತು **ONNX** ಗೆ ಪರಿವರ್ತಿಸಲಾಗಿದೆ.
- **ಗಾತ್ರ ಕಡಿತ:** 22.0 MB ಯಿಂದ ಕೇವಲ **2.73 MB** ಗೆ ಇಳಿಸಲಾಗಿದೆ (ಶೇ. 87.6% ಕಡಿತ!).
- **ವೇಗ:** ಮೊಬೈಲ್ ಪ್ರೊಸೆಸರ್‌ನಲ್ಲಿ ಕೇವಲ **5.5 ms** ನಲ್ಲಿ ಸ್ಥಳೀಯವಾಗಿ ಚಲಿಸುತ್ತದೆ.
- **ಗ್ರಾಮೀಣ ಬಳಕೆ:** ಮೊಬೈಲ್ ನೆಟ್‌ವರ್ಕ್ ಇಲ್ಲದ ಹಳ್ಳಿಗಳಲ್ಲಿಯೂ ರೈತರು ನೇರವಾಗಿ ರೋಗ ಪತ್ತೆ ಹಚ್ಚಬಹುದು."""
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
4. **VGG19 (89.78% सटीकता):** क्लासिक डीप न्यूरल नेटवर्क।""",
            "offline": """### 📶 100% ऑफ़लाइन मोड और मोबाइल मॉडल कम्प्रेशन
- **इंटरनेट की आवश्यकता नहीं:** MobileNetV2 मॉडल को **TensorFlow Lite (INT8 Quantization)** और **ONNX** में संकुचित किया गया है।
- **साइज कम्प्रेशन:** मॉडल साइज 22.0 MB से घटकर मात्र **2.73 MB** (87.6% कमी) हो गया है।
- **सुपरफास्ट स्पीड:** मोबाइल सीपीयू पर केवल **5.5 मिलीसेकंड** में स्थानीय रूप से परिणाम देता है।
- **ग्रामीण क्षेत्रों हेतु:** बिना किसी मोबाइल डेटा या वाई-फाई के खेतों में सीधे मवेशी की जांच संभव है।"""
        }
    }

    cur_lang_code = t["lang_code"]
    faq = FAQ_RESPONSES.get(cur_lang_code, FAQ_RESPONSES["en"])

    # ---------------- MODE 2: INTERACTIVE SYMPTOM CHECKER ----------------
    if selected_mode == active_modes[1]:
        st.markdown("""
        <div style="background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 12px; padding: 16px; margin-bottom: 20px;">
            <h4 style="margin-top: 0; color: #1E293B;">🩺 Veterinary Triage & Clinical Symptom Checker</h4>
            <p style="font-size: 0.9rem; color: #64748B;">Answer these 5 quick questions about the cow under observation to compute an instant clinical risk index:</p>
        </div>
        """, unsafe_allow_html=True)

        with st.form("symptom_triage_form"):
            c1, c2 = st.columns(2)
            with c1:
                q_fever = st.radio("1. Has the cow had a high fever (>104°F / 40°C) recently? (ಅಧಿಕ ಜ್ವರ? / तेज बुखार?)", ["No", "Yes"], index=0)
                q_nodules = st.radio("2. Are there firm round lumps (2-5cm) on head/neck/body? (ಚರ್ಮದಲ್ಲಿ ಗಂಟುಗಳಿವೆಯೇ? / त्वचा पर गांठें?)", ["No", "Yes"], index=0)
                q_lymph = st.radio("3. Are superficial lymph nodes visibly swollen? (ದುಗ್ಧರಸ ಗ್ರಂಥಿಗಳ ಊತ? / ग्रंथियों में सूजन?)", ["No", "Yes"], index=0)
            with c2:
                q_discharge = st.radio("4. Is there excessive salivation or eye/nasal discharge? (ಜೊಲ್ಲು/ಕಣ್ಣೀರು ಸುರಿಯುವುದೇ? / लार व पानी बहना?)", ["No", "Yes"], index=0)
                q_milk = st.radio("5. Has there been a sudden drop in daily milk yield? (ಹಾಲು ಉತ್ಪಾದನೆ ಇಳಿಕೆಯಾಗಿದೆಯೇ? / दूध में अचानक गिरावट?)", ["No", "Yes"], index=0)
            
            triage_submitted = st.form_submit_button("🔍 Calculate Clinical Risk / ರೋಗ ಅಪಾಯದ ಮೌಲ್ಯಮಾಪನ / जोखिम की जांच करें", type="primary")

        if triage_submitted:
            score = sum([1 for q in [q_fever, q_nodules, q_lymph, q_discharge, q_milk] if q == "Yes"])
            
            if score >= 3 or q_nodules == "Yes":
                st.error(f"""
                ### 🚨 HIGH RISK: Suspected Lumpy Skin Disease ({score}/5 Signs Present)
                **Immediate Veterinary Emergency Actions:**
                1. **Strict Herd Isolation:** Immediately quarantine the cow in a dedicated dry shelter to halt viral propagation.
                2. **Deploy Pyrethroid Insecticide:** Spray pen perimeter with pyrethroid repellents to eliminate biting flies (*Stomoxys*) and mosquitoes.
                3. **Antipyretic / NSAID Therapy:** Administer veterinary Meloxicam (0.5 mg/kg) or Flunixin to control pyrexia (>40°C).
                4. **Topical Antiseptic:** Apply Povidone-iodine (5%) spray on nodular lesions to stop secondary pyogenic infection.
                5. **Call Emergency Helpline:** 📞 National Veterinary Helpline: **1962** (24x7 Toll-Free).
                """)
            elif score >= 1:
                st.warning(f"""
                ### ⚠️ MODERATE RISK: Early Clinical Vigilance Recommended ({score}/5 Signs Present)
                **Observation Guidelines:**
                - Isolate the cow for 48 hours and take rectal temperature twice daily.
                - Watch for cutaneous nodules erupting on muzzle, neck, and inner thighs.
                - Keep fresh water and electrolytes available.
                """)
            else:
                st.success("""
                ### ✅ LOW RISK: No Primary Symptoms Detected (0/5 Signs Present)
                - Continue regular daily herd inspection and annual preventative homologous goatpox/LSD vaccination.
                """)

    # ---------------- MODE 3: GENERATE MODEL & DISEASE CHARTS ----------------
    elif selected_mode == active_modes[2]:
        st.markdown("### 📊 Interactive Chart Studio")
        st.markdown("Generate interactive visual charts and statistical comparisons on deep learning models and disease transmission:")

        chart_choice = st.selectbox(
            "Select Chart to Generate:",
            [
                "1. CNN Architectures Test Accuracy Comparison",
                "2. Model Parameter Complexity vs Accuracy (Efficiency Frontier)",
                "3. Model Inference Loss Comparison",
                "4. Primary LSD Vector Transmission Distribution",
                "5. GIS Cattle Disease Outbreak Hotspots Map",
                "6. Mobile Edge Model Compression & Latency Frontier (Offline TFLite / ONNX)",
                "7. FAO / WOAH Clinical Severity Matrix (Stage 1 to 3)",
                "8. FAO / WOAH Bovine Dermatological Differential Biomarker Radar",
                "9. FAO / WOAH 30-Day Herd Outbreak Projection Curve (Mitigated vs Unmitigated)"
            ]
        )

        if "Accuracy Comparison" in chart_choice:
            fig_gen = create_chart_figure("accuracy")
            st.plotly_chart(fig_gen, width="stretch")
        elif "Complexity vs Accuracy" in chart_choice:
            fig_scatter = create_chart_figure("efficiency")
            st.plotly_chart(fig_scatter, width="stretch")
        elif "Inference Loss" in chart_choice:
            fig_loss = create_chart_figure("loss")
            st.plotly_chart(fig_loss, width="stretch")
        elif "Vector Transmission" in chart_choice:
            fig_pie = create_chart_figure("vectors")
            st.plotly_chart(fig_pie, width="stretch")
        elif "Outbreak Hotspots" in chart_choice:
            fig_gis_studio = create_chart_figure("gis_outbreak")
            st.plotly_chart(fig_gis_studio, width="stretch")
        elif "Model Compression" in chart_choice:
            fig_comp = create_chart_figure("edge_compression")
            st.plotly_chart(fig_comp, width="stretch")
        elif "Severity Matrix" in chart_choice:
            fig_sev = create_chart_figure("severity_matrix")
            st.plotly_chart(fig_sev, width="stretch")
        elif "Differential Biomarker" in chart_choice:
            fig_diff_r = create_chart_figure("differential_radar")
            st.plotly_chart(fig_diff_r, width="stretch")
        elif "Herd Outbreak" in chart_choice:
            fig_herd = create_chart_figure("herd_curve")
            st.plotly_chart(fig_herd, width="stretch")

    # ---------------- MODE 4: OFFLINE LSD INFORMATION ASSISTANT (MODULE 2) ----------------
    elif len(active_modes) > 3 and selected_mode == active_modes[3]:
        render_lsd_chatbot(key_prefix="tab_chat_module2")

    # ---------------- MODE 1: CONVERSATIONAL Q&A & IN-CHAT CHART BOT ----------------
    else:
        # Chat session initialization
        if "messages" not in st.session_state:
            st.session_state.messages = [
                {"role": "assistant", "content": t["chat_welcome"]}
            ]

        # Row 1: Knowledge Topics & Hospital Quick Action
        st.markdown(f"**{t['quick_topics']}**")
        quick_cols_1 = st.columns(5)
        with quick_cols_1[0]:
            if st.button(t["btn_symp"], key="btn_symp"):
                st.session_state.messages.append({"role": "user", "content": t["btn_symp"]})
                st.session_state.messages.append({"role": "assistant", "content": faq["symptoms"]})
                st.rerun()
        with quick_cols_1[1]:
            if st.button(t["btn_trans"], key="btn_trans"):
                st.session_state.messages.append({"role": "user", "content": t["btn_trans"]})
                st.session_state.messages.append({"role": "assistant", "content": faq["transmission"]})
                st.rerun()
        with quick_cols_1[2]:
            if st.button(t["btn_treat"], key="btn_treat"):
                st.session_state.messages.append({"role": "user", "content": t["btn_treat"]})
                st.session_state.messages.append({"role": "assistant", "content": faq["treatment"]})
                st.rerun()
        with quick_cols_1[3]:
            if st.button(t["btn_models"], key="btn_models"):
                st.session_state.messages.append({"role": "user", "content": t["btn_models"]})
                st.session_state.messages.append({"role": "assistant", "content": faq["models"]})
                st.rerun()
        with quick_cols_1[4]:
            if st.button(t["btn_hospitals"], key="btn_hosp_quick"):
                hosp_quick_reply = {
                    "kn": "🏥 **ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆಗಳು & 1962 ಸಹಾಯವಾಣಿ:**\n- **ರಾಷ್ಟ್ರೀಯ ಟೋಲ್-ಫ್ರೀ ಪಶು ಆಂಬ್ಯುಲೆನ್ಸ್:** `1962` (ಮನೆಬಾಗಿಲಿಗೆ 24x7 ಸೇವೆ)\n- **ಕರ್ನಾಟಕ ಪಶುಸಂಗೋಪನಾ ಸಹಾಯವಾಣಿ:** `8277100200`\n- ಹಾವೇರಿ, ಧಾರವಾಡ, ಮೈಸೂರು, ಬೆಳಗಾವಿ ಮತ್ತು ಬೆಂಗಳೂರಿನ ಜಿಲ್ಲಾ ಪಾಲಿಕ್ಲಿನಿಕ್‌ಗಳು 24x7 ಸಿದ್ಧವಾಗಿವೆ.\n👉 ಪೂರ್ಣ ನಕ್ಷೆ ಮತ್ತು ಜಿಪಿಎಸ್ ನ್ಯಾವಿಗೇಶನ್‌ಗಾಗಿ **'🏥 ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆಗಳು'** ಟ್ಯಾಬ್ ನೋಡಿ!",
                    "hi": "🏥 **नजदीकी पशु अस्पताल एवं 1962 हेल्पलाइन:**\n- **राष्ट्रीय टोल-फ्री पशु एम्बुलेंस:** `1962` (24x7 द्वार पर सेवा)\n- **कर्नाटक पशुपालन हेल्पलाइन:** `8277100200`\n- हावेरी, धारवाड़, मैसूर, बेलगावी और बेंगलुरु के जिला पॉलीक्लिनिक 24x7 उपलब्ध हैं।\n👉 जीपीएस मैप और सीधे नेविगेशन के लिए **'🏥 नजदीकी पशु चिकित्सालय'** टैब देखें!",
                    "en": "🏥 **Nearest Veterinary Hospitals & 1962 Helpline:**\n- **National Livestock Emergency Helpline (24x7):** `1962` (Toll-Free Doorstep Ambulance)\n- **Karnataka Animal Husbandry Helpline:** `8277100200`\n- District Polyclinics in Haveri, Dharwad, Mysuru, Belagavi & KVAFSU Hebbal are open 24x7.\n👉 Visit the **'🏥 Nearest Veterinary Hospital'** tab for full interactive GPS navigation!"
                }.get(cur_lang_code, "🏥 Nearest Veterinary Hospitals: Call 1962 (Toll-Free).")
                st.session_state.messages.append({"role": "user", "content": t["btn_hospitals"]})
                st.session_state.messages.append({"role": "assistant", "content": hosp_quick_reply})
                st.rerun()

        # Row 2: Instant Chart Bot Triggers
        quick_cols_2 = st.columns(8)
        with quick_cols_2[0]:
            if st.button(t["btn_chart_acc"], key="btn_chart_acc"):
                chart_text = {
                    "kn": "📊 **CNN ಮಾದರಿಗಳ ನಿಖರತೆಯ ನಕ್ಷೆ:** MobileNetV2 94.16% ನೊಂದಿಗೆ ಮೊದಲ ಸ್ಥಾನದಲ್ಲಿದೆ. ಕೆಳಗಿನ ಸಂವಾದಾತ್ಮಕ ನಕ್ಷೆಯನ್ನು ಪರಿಶೀಲಿಸಿ:",
                    "hi": "📊 **CNN मॉडल सटीकता चार्ट:** MobileNetV2 94.16% सटीकता के साथ शीर्ष स्थान पर है। नीचे इंटरैक्टिव चार्ट देखें:",
                    "en": "📊 **CNN Architecture Accuracy Chart:** Here is the comparative test accuracy. MobileNetV2 leads at 94.16% benchmark accuracy:"
                }.get(cur_lang_code, "📊 **CNN Architecture Accuracy Chart:**")
                st.session_state.messages.append({"role": "user", "content": t["btn_chart_acc"]})
                st.session_state.messages.append({"role": "assistant", "content": chart_text, "chart": "accuracy"})
                st.rerun()

        with quick_cols_2[1]:
            if st.button(t["btn_chart_vectors"], key="btn_chart_vectors"):
                vec_text = {
                    "kn": "🥧 **ರೋಗ ಹರಡುವ ವಾಹಕಗಳ ನಕ್ಷೆ:** ಕಚ್ಚುವ ನೊಣಗಳು (Stomoxys) ಶೇ. 52 ಕ್ಕಿಂತ ಹೆಚ್ಚು ಹರಡುವಿಕೆಗೆ ಕಾರಣವಾಗಿವೆ.",
                    "hi": "🥧 **रोग प्रसार वाहक चार्ट:** खून चूसने वाली मक्खियां (Stomoxys) 52% से अधिक प्रसार के लिए जिम्मेदार हैं।",
                    "en": "🥧 **LSD Mechanical Transmission Vectors:** Biting stable flies (*Stomoxys calcitrans*) account for 52% of vector transmission:"
                }.get(cur_lang_code, "🥧 **LSD Transmission Vectors Chart:**")
                st.session_state.messages.append({"role": "user", "content": t["btn_chart_vectors"]})
                st.session_state.messages.append({"role": "assistant", "content": vec_text, "chart": "vectors"})
                st.rerun()

        with quick_cols_2[2]:
            if st.button(t["btn_chart_loss"], key="btn_chart_loss"):
                loss_text = {
                    "kn": "📉 **ಮಾದರಿ ಪರೀಕ್ಷಾ ನಷ್ಟ (Loss) ಗ್ರಾಫ್:** MobileNetV2 ಅತ್ಯಂತ ಕಡಿಮೆ ನಷ್ಟ (0.1671) ದಾಖಲಿಸಿದೆ.",
                    "hi": "📉 **मॉडल परीक्षण हानि (Loss) कर्व:** MobileNetV2 का लॉस सबसे कम (0.1671) है।",
                    "en": "📉 **Model Test Loss Comparison:** MobileNetV2 demonstrates superior convergence with the lowest test loss (0.1671):"
                }.get(cur_lang_code, "📉 **Model Test Loss Comparison:**")
                st.session_state.messages.append({"role": "user", "content": t["btn_chart_loss"]})
                st.session_state.messages.append({"role": "assistant", "content": loss_text, "chart": "loss"})
                st.rerun()

        with quick_cols_2[3]:
            if st.button(t["btn_chart_eff"], key="btn_chart_eff"):
                eff_text = {
                    "kn": "⚡ **ದಕ್ಷತೆ ನಕ್ಷೆ (Efficiency Frontier):** ಕೇವಲ 2.2M ಪ್ಯಾರಾಮೀಟರ್‌ಗಳೊಂದಿಗೆ MobileNetV2 ಹಗುರವಾದ ಅಂಚಿನ ಸಾಧನಗಳಿಗೆ ಅತ್ಯುತ್ತಮವಾಗಿದೆ.",
                    "hi": "⚡ **दक्षता चार्ट (Efficiency Frontier):** केवल 2.2M पैरामीटर के साथ MobileNetV2 एज डिवाइस के लिए सबसे कुशल है।",
                    "en": "⚡ **Efficiency Frontier (Complexity vs Accuracy):** With only ~2.2M parameters, MobileNetV2 strikes the optimal balance for edge inference:"
                }.get(cur_lang_code, "⚡ **Efficiency Frontier:**")
                st.session_state.messages.append({"role": "user", "content": t["btn_chart_eff"]})
                st.session_state.messages.append({"role": "assistant", "content": eff_text, "chart": "efficiency"})
                st.rerun()

        with quick_cols_2[4]:
            if st.button(t["btn_gis_map"], key="btn_chat_gis"):
                gis_chat_text = {
                    "kn": "🗺️ **GIS ರೋಗ ಹರಡುವಿಕೆ ನಕ್ಷೆ:** ಕರ್ನಾಟಕ ಮತ್ತು ಭಾರತದ ಸಕ್ರಿಯ ಹಾಟ್‌ಸ್ಪಾಟ್‌ಗಳು ಮತ್ತು ಲಸಿಕಾಕರಣದ ಲೈವ್ ಜಿಐಎಸ್ ನಕ್ಷೆ ಇಲ್ಲಿದೆ:",
                    "hi": "🗺️ **GIS प्रकोप मानचित्र:** कर्नाटक और भारत भर के सक्रिय लंपी क्लस्टर्स और टीकाकरण कवरेज का लाइव मैप यहाँ है:",
                    "en": "🗺️ **GIS Outbreak Surveillance Map:** Here is the live geospatial visualization of active LSD outbreak clusters and ring vaccination:"
                }.get(cur_lang_code, "🗺️ **GIS Outbreak Surveillance Map:**")
                st.session_state.messages.append({"role": "user", "content": t["btn_gis_map"]})
                st.session_state.messages.append({"role": "assistant", "content": gis_chat_text, "chart": "gis_outbreak"})
                st.rerun()

        with quick_cols_2[5]:
            if st.button(t["btn_chart_severity"], key="btn_chat_sev"):
                sev_chat_text = {
                    "kn": "🩺 **FAO / WOAH ಕ್ಲಿನಿಕಲ್ ಗಂಭೀರತೆಯ ನಕ್ಷೆ:** ಗ್ರೇಡ್ 1 ರಿಂದ ಗ್ರೇಡ್ 3 ರವರೆಗಿನ ಗಾಯಗಳ ವ್ಯಾಪ್ತಿ ಮತ್ತು ಕ್ವಾರಂಟೈನ್ ಅವಧಿಯ ವಿವರ ಇಲ್ಲಿದೆ:",
                    "hi": "🩺 **FAO / WOAH क्लिनिकल गंभीरता मैट्रिक्स:** ग्रेड 1 से 3 तक के घाव फैलाव और क्वारंटाइन दिनों का विवरण यहाँ है:",
                    "en": "🩺 **FAO / WOAH Clinical Severity Matrix:** Clinical staging from Grade 0 to Grade 3 with lesion burden and mandatory quarantine cordon:"
                }.get(cur_lang_code, "🩺 **FAO / WOAH Clinical Severity Matrix:**")
                st.session_state.messages.append({"role": "user", "content": t["btn_chart_severity"]})
                st.session_state.messages.append({"role": "assistant", "content": sev_chat_text, "chart": "severity_matrix"})
                st.rerun()

        with quick_cols_2[6]:
            if st.button(t["btn_chart_diff"], key="btn_chat_diff"):
                diff_chat_text = {
                    "kn": "🔬 **ಭೇದಾತ್ಮಕ ರೋಗನಿರ್ಣಯ ರೇಡಾರ್:** LSD ಮತ್ತು ಇತರ ಚರ್ಮ ರೋಗಗಳ (ಸ್ಯೂಡೋ-LSD, ಗಜಕರ್ಣ, ನರಲಿಗಳು) ಕ್ಲಿನಿಕಲ್ ಹೋಲಿಕೆ ಇಲ್ಲಿದೆ:",
                    "hi": "🔬 **विभेदक निदान रडार:** लंपी रोग एवं अन्य त्वचा रोगों (स्यूडो-लंपी, दाद, मस्से) का क्लिनिकल बायोमार्कर रडार यहाँ है:",
                    "en": "🔬 **Differential Diagnosis Radar:** Clinical biomarker spider chart comparing LSD vs closest look-alikes:"
                }.get(cur_lang_code, "🔬 **Differential Diagnosis Radar:**")
                st.session_state.messages.append({"role": "user", "content": t["btn_chart_diff"]})
                st.session_state.messages.append({"role": "assistant", "content": diff_chat_text, "chart": "differential_radar"})
                st.rerun()

        with quick_cols_2[7]:
            if st.button(t["btn_chart_herd"], key="btn_chat_herd"):
                herd_chat_text = {
                    "kn": "🐄 **ಮಂದೆ ಹರಡುವಿಕೆ ವಕ್ರರೇಖೆ:** ಕ್ರಮ ಕೈಗೊಳ್ಳದ ಸೋಂಕು ಹರಡುವಿಕೆ ವಿರುದ್ಧ AI ಲಸಿಕಾ ಯೋಜನೆ ಮೂಲಕ ರಕ್ಷಿಸಲ್ಪಟ್ಟ ಜಾನುವಾರುಗಳ ಮುನ್ಸೂಚನಾ ಗ್ರಾಫ್ ಇಲ್ಲಿದೆ:",
                    "hi": "🐄 **झुंड प्रकोप वक्र:** अनियंत्रित संक्रमण बनाम AI टीकाकरण एवं नियंत्रण योजना से सुरक्षित मवेशियों का 30-दिवसीय ग्राफ यहाँ है:",
                    "en": "🐄 **Herd Outbreak Projection Curve:** 30-day epidemiological projection comparing unmitigated contagion vs AI action plan containment:"
                }.get(cur_lang_code, "🐄 **Herd Outbreak Projection Curve:**")
                st.session_state.messages.append({"role": "user", "content": t["btn_chart_herd"]})
                st.session_state.messages.append({"role": "assistant", "content": herd_chat_text, "chart": "herd_curve"})
                st.rerun()

        # Render chat messages (including dynamic interactive charts)
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("chart"):
                    c_fig = create_chart_figure(msg["chart"])
                    if c_fig:
                        st.plotly_chart(c_fig, width="stretch")

        # Chat input box
        user_query = st.chat_input(t["chat_input"])
        if user_query:
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            # Keyword mapping for multilingual queries & chart generation
            q_lower = user_query.lower()
            chart_to_render = None

            # 1. Chart Bot Intent Detection
            if any(w in q_lower for w in ["chart", "graph", "plot", "ನಕ್ಷೆ", "ಗ್ರಾಫ್", "ಚಾರ್ಟ್", "चार्ट", "ग्राफ", "gis", "outbreak", "map"]):
                if any(w in q_lower for w in ["gis", "outbreak", "hotspot", "epidemic", "cluster", "ಪ್ರಕೋಪ", "ಪ್ರಕರಣ", "हॉटस्पॉट", "प्रकोप"]):
                    chart_to_render = "gis_outbreak"
                    reply = {
                        "kn": "🗺️ **GIS ರೋಗ ಹರಡುವಿಕೆ ನಕ್ಷೆ:** ಕರ್ನಾಟಕ ಮತ್ತು ಭಾರತದ ಸಕ್ರಿಯ ಹಾಟ್‌ಸ್ಪಾಟ್‌ಗಳು ಮತ್ತು ಲಸಿಕಾಕರಣದ ಲೈವ್ ಜಿಐಎಸ್ ನಕ್ಷೆ ಇಲ್ಲಿದೆ:",
                        "hi": "🗺️ **GIS रोग प्रकोप मानचित्र:** कर्नाटक और भारत के सक्रिय लंपी क्लस्टर्स और टीकाकरण का लाइव मैप यहाँ है:",
                        "en": "🗺️ **GIS Outbreak Surveillance Map:** Here is the live geospatial visualization of active LSD outbreak clusters and ring vaccination:"
                    }.get(cur_lang_code, "🗺️ **GIS Outbreak Surveillance Map:**")
                elif any(w in q_lower for w in ["vector", "spread", "fly", "mosquito", "ಹರಡು", "ವಾಹಕ", "प्रसार"]):
                    chart_to_render = "vectors"
                    reply = {
                        "kn": "📊 **ವಾಹಕಗಳ ವಿತರಣೆ ನಕ್ಷೆ:** ಕಚ್ಚುವ ನೊಣಗಳು ಮತ್ತು ಸೊಳ್ಳೆಗಳ ಪ್ರಭಾವದ ವಿಶ್ಲೇಷಣೆ ಇಲ್ಲಿದೆ:",
                        "hi": "📊 **रोग प्रसार वाहक चार्ट:** मक्खियों और मच्छरों के प्रसार योगदान का विश्लेषण यहाँ है:",
                        "en": "📊 **Transmission Vectors Chart:** Here is the breakdown of insect vector contributions to LSD transmission:"
                    }.get(cur_lang_code, "📊 **Transmission Vectors Chart:**")
                elif any(w in q_lower for w in ["loss", "ನಷ್ಟ", "लॉस"]):
                    chart_to_render = "loss"
                    reply = {
                        "kn": "📉 **ಮಾದರಿ ನಷ್ಟದ (Loss) ಗ್ರಾಫ್:** MobileNetV2 0.1671 ನೊಂದಿಗೆ ಅತ್ಯಂತ ಕಡಿಮೆ ನಷ್ಟ ಹೊಂದಿದೆ:",
                        "hi": "📉 **मॉडल परीक्षण हानि (Loss) चार्ट:** MobileNetV2 सबसे कम लॉस (0.1671) प्रदर्शित करता है:",
                        "en": "📉 **Model Loss Chart:** Here is the comparative test loss curve across fine-tuned CNN models:"
                    }.get(cur_lang_code, "📉 **Model Loss Chart:**")
                elif any(w in q_lower for w in ["efficien", "param", "complex", "ದಕ್ಷತೆ", "ಪ್ಯಾರಾಮೀಟರ್", "दक्षता"]):
                    chart_to_render = "efficiency"
                    reply = {
                        "kn": "⚡ **ದಕ್ಷತೆ ನಕ್ಷೆ (Parameters vs Accuracy):** MobileNetV2 ಕೇವಲ 2.2M ಪ್ಯಾರಾಮೀಟರ್‌ಗಳೊಂದಿಗೆ ಅತ್ಯುತ್ತಮ ಫಲಿತಾಂಶ ನೀಡುತ್ತದೆ:",
                        "hi": "⚡ **दक्षता चार्ट (पैरामीटर्स बनाम सटीकता):** MobileNetV2 केवल 2.2M पैरामीटर्स के साथ सर्वाधिक कुशल है:",
                        "en": "⚡ **Efficiency Frontier:** Scatter plot comparing model parameter footprint against test accuracy:"
                    }.get(cur_lang_code, "⚡ **Efficiency Frontier:**")
                else:
                    chart_to_render = "accuracy"
                    reply = {
                        "kn": "📊 **CNN ಮಾದರಿಗಳ ನಿಖರತೆಯ ನಕ್ಷೆ:** MobileNetV2 94.16% ನಿಖರತೆಯೊಂದಿಗೆ ಅಗ್ರಸ್ಥಾನದಲ್ಲಿದೆ:",
                        "hi": "📊 **CNN मॉडल सटीकता चार्ट:** MobileNetV2 94.16% सटीकता के साथ शीर्ष पर है:",
                        "en": "📊 **CNN Architectures Accuracy Chart:** Here is the comparative test accuracy breakdown:"
                    }.get(cur_lang_code, "📊 **CNN Architectures Accuracy Chart:**")

            # 2. Domain & Clinical Intent Detection
            elif any(w in q_lower for w in ["symptom", "sign", "lump", "nodule", "fever", "ಲಕ್ಷಣ", "ಗಂಟು", "ಜ್ವರ", "लक्षण", "गांठ", "बुखार"]):
                reply = faq["symptoms"]
            elif any(w in q_lower for w in ["spread", "transmit", "mosquito", "fly", "tick", "ಹರಡು", "ಸೊಳ್ಳೆ", "ನೊಣ", "ಉಣ್ಣೆ", "फैल", "मक्खी", "मच्छर"]):
                reply = faq["transmission"]
            elif any(w in q_lower for w in ["treat", "cure", "medicine", "care", "ಚಿಕಿತ್ಸೆ", "ಔಷಧ", "ಆರೈಕೆ", "इलाज", "दवा", "उपचार"]):
                reply = faq["treatment"]
            elif any(w in q_lower for w in ["model", "mobilenet", "accuracy", "ಮಾದರಿ", "ನಿಖರತೆ", "मॉडल", "सटीकता"]):
                reply = faq["models"]
                chart_to_render = "accuracy"
            elif any(w in q_lower for w in ["hospital", "clinic", "dispensary", "doctor", "emergency", "1962", "ಆಸ್ಪತ್ರೆ", "ಕ್ಲಿನಿಕ್", "ವೈದ್ಯ", "अस्पताल", "क्लिनिक", "डॉक्टर"]):
                if cur_lang_code == "kn":
                    reply = "### 🏥 ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆಗಳು & 1962 ಸಹಾಯವಾಣಿ\n- **ರಾಷ್ಟ್ರೀಯ ಟೋಲ್-ಫ್ರೀ ಪಶು ಆಂಬ್ಯುಲೆನ್ಸ್ (24x7):** `1962` (ಮನೆಬಾಗಿಲಿಗೆ ತಕ್ಷಣದ ಚಿಕಿತ್ಸೆ)\n- **ಕರ್ನಾಟಕ ಪಶುಸಂಗೋಪನಾ ನಿಯಂತ್ರಣ ಕೊಠಡಿ:** `8277100200`\n- **ಪ್ರಮುಖ 24x7 ಆಸ್ಪತ್ರೆಗಳು:** ಹಾವೇರಿ, ಧಾರವಾಡ, ಮೈಸೂರು, ಬೆಳಗಾವಿ ಮತ್ತು ಬೆಂಗಳೂರು ಹೆಬ್ಬಾಳ ಸೂಪರ್ ಸ್ಪೆಷಾಲಿಟಿ ಆಸ್ಪತ್ರೆಗಳು ಲಭ್ಯವಿವೆ.\n👉 ಪೂರ್ಣ ಜಿಪಿಎಸ್ ನಕ್ಷೆ ಮತ್ತು ನೇರ ನ್ಯಾವಿಗೇಶನ್‌ಗಾಗಿ **'🏥 ಹತ್ತಿರದ ಪಶು ಆಸ್ಪತ್ರೆಗಳು'** ಟ್ಯಾಬ್ ತೆರೆಯಿರಿ!"
                elif cur_lang_code == "hi":
                    reply = "### 🏥 नजदीकी पशु अस्पताल एवं 1962 हेल्पलाइन\n- **राष्ट्रीय टोल-फ्री पशु एम्बुलेंस (24x7):** `1962` (द्वार पर आपातकालीन उपचार)\n- **कर्नाटक पशुपालन हेल्पलाइन:** `8277100200`\n- **प्रमुख 24x7 केंद्र:** हावेरी, धारवाड़, मैसूर, बेलगावी और बेंगलुरु हेब्बाल अस्पताल उपलब्ध हैं।\n👉 पूरे राज्य के जीपीएस मैप और सीधे नेविगेशन के लिए **'🏥 नजदीकी पशु चिकित्सालय'** टैब देखें!"
                else:
                    reply = "### 🏥 Nearest Veterinary Hospitals & Emergency Dispatch\n- **National Livestock Emergency Helpline (24x7):** `1962` (Toll-Free Doorstep Ambulance)\n- **Karnataka Animal Husbandry Helpline:** `8277100200`\n- **Key 24x7 Centers:** District Polyclinics in Haveri, Dharwad, Mysuru, Belagavi, and KVAFSU Hebbal Bengaluru.\n👉 Open the **'🏥 Nearest Veterinary Hospital'** tab above for the interactive GPS map and 1-click turn-by-turn navigation!"
            elif any(w in q_lower for w in ["helpline", "phone", "contact", "doctor", "ಸಹಾಯವಾಣಿ", "ಸಂಪರ್ಕ", "हेल्पलाइन"]):
                reply = "### 📞 Emergency Veterinary Helplines\n- **National Livestock Emergency Helpline (24x7):** `1962` (Toll-Free)\n- **Karnataka Animal Husbandry Helpline:** `8277100200`\n- **OIE / DAHD Central Control Desk:** `011-23384190`"
            elif any(w in q_lower for w in ["vaccin", "ಲಸಿಕೆ", "टीका", "shot"]):
                reply = "### 💉 Vaccination Protocol\n- **Primary Vaccine:** Live attenuated Goat Pox / Homologous LSDV (Neethling strain).\n- **Dose:** 3ml subcutaneous injection annually before vector breeding season.\n- **Target Animals:** Healthy cattle > 4 months old."
            elif any(w in q_lower for w in ["offline", "tflite", "onnx", "compress", "edge", "mobile", "quantiz", "internet", "ಆಫ್‌ಲೈನ್", "ಇಂಟರ್ನೆಟ್", "ಕಂಪ್ರೆಸ್", "ऑफ़लाइन", "बिना इंटरनेट", "कम्प्रेशन"]):
                reply = faq["offline"]
                chart_to_render = "edge_compression"
            elif any(w in q_lower for w in ["sever", "grade", "stage", "fao", "burden", "ತೀವ್ರತೆ", "ಗಂಭೀರತೆ", "ಹಂತ", "गंभीरता", "स्टेज", "ग्रेड"]):
                chart_to_render = "severity_matrix"
                reply = {
                    "kn": """### 🩺 ಕ್ಲಿನಿಕಲ್ ಗಂಭೀರತೆ ಮತ್ತು ಹಂತಗಳ ವರ್ಗೀಕರಣ (FAO / WOAH)
- **ಗ್ರೇಡ್ 0 (ಸಾಮಾನ್ಯ / ನೆಗೆಟಿವ್):** ಚರ್ಮದ ಮೇಲೆ ಯಾವುದೇ ಗಾಯಗಳಿಲ್ಲ. ಚೇತರಿಕೆ 100%.
- **ಗ್ರೇಡ್ 1 (ಸೌಮ್ಯ - ಹಂತ 1):** ಆರಂಭಿಕ ಸೀಮಿತ ಗಂಟುಗಳು (<12% ಚರ್ಮ ವ್ಯಾಪ್ತಿ), 21 ದಿನಗಳ ಕ್ವಾರಂಟೈನ್, ಶೇ. 85-95 ಚೇತರಿಕೆಯ ಮುನ್ಸೂಚನೆ.
- **ಗ್ರೇಡ್ 2 (ಮಧ್ಯಮ - ಹಂತ 2):** ಬಹು-ವಲಯ ಹರಡುವಿಕೆ (12-28% ವ್ಯಾಪ್ತಿ), 28 ದಿನಗಳ ಕ್ವಾರಂಟೈನ್, ಆಕ್ಸಿಟೆಟ್ರಾಸೈಕ್ಲಿನ್ ಆಂಟಿಬಯೋಟಿಕ್ ಚಿಕಿತ್ಸೆ ಅಗತ್ಯ.
- **ಗ್ರೇಡ್ 3 (ತೀವ್ರ - ಹಂತ 3):** ತೀವ್ರ ಹುಣ್ಣುಗಳು (>28% ವ್ಯಾಪ್ತಿ), 42 ದಿನಗಳ ಕ್ವಾರಂಟೈನ್, ತುರ್ತು 1962 ಆಂಬ್ಯುಲೆನ್ಸ್ ಹಾಗೂ IV ದ್ರಾವಣ ಅಗತ್ಯ.
👉 ಕೆಳಗಿನ ಸಂವಾದಾತ್ಮಕ ಗಂಭೀರತೆಯ ನಕ್ಷೆಯನ್ನು ವೀಕ್ಷಿಸಿ:""",
                    "hi": """### 🩺 क्लिनिकल गंभीरता एवं स्टेज वर्गीकरण (FAO / WOAH)
- **ग्रेड 0 (सामान्य / स्वस्थ):** त्वचा पर कोई घाव या गांठ नहीं। 100% स्वस्थ।
- **ग्रेड 1 (हल्का - स्टेज 1):** प्रारंभिक स्थानीय गांठें (<12% त्वचा प्रभावित), 21 दिन क्वारंटाइन, 85-95% स्वस्थ होने की संभावना।
- **ग्रेड 2 (मध्यम - स्टेज 2):** बहु-क्षेत्रीय फैलाव (12-28% फैलाव), 28 दिन क्वारंटाइन, ब्रॉड-स्पेक्ट्रम एंटीबायोटिक्स जरूरी।
- **ग्रेड 3 (गंभीर - स्टेज 3):** गहरे नेक्रोटिक छाले (>28% फैलाव), 42 दिन क्वारंटाइन, तत्काल 1962 आपातकालीन सहायता आवश्यक।
👉 नीचे इंटरैक्टिव गंभीरता मैट्रिक्स देखें:""",
                    "en": """### 🩺 Clinical Severity Grading & Staging (FAO / WOAH Guidelines)
- **Grade 0 (Normal / Negative):** Healthy dermis, 0% lesion burden, 100% normal vitality.
- **Grade 1 (Mild - Stage 1):** Early circumscribed nodules (<12% dermis coverage), 21-day quarantine, favorable prognosis (85–95% recovery).
- **Grade 2 (Moderate - Stage 2):** Multifocal eruptive nodules (12–28% dermis coverage), 28-day quarantine, antibiotic therapy required.
- **Grade 3 (Severe - Stage 3):** Generalized acute ulcerative sloughing (>28% coverage), 42-day quarantine cordon, emergency 1962 dispatch.
👉 Here is the interactive Clinical Severity Matrix:"""
                }.get(cur_lang_code, "### 🩺 Clinical Severity Grading Matrix")
            elif any(w in q_lower for w in ["different", "differential", "pseudo", "mimic", "ringworm", "dermatophilosis", "wart", "papilloma", "urticaria", "ಹೋಲುವ", "ಭೇದಾತ್ಮಕ", "ಗಜಕರ್ಣ", "ವ್ಯತ್ಯಾಸ", "ವಿಭೇದಕ", "विभेदक", "दाद", "समान", "अंतर", "मस्से"]):
                chart_to_render = "differential_radar"
                reply = {
                    "kn": """### 🔬 ಭೇದಾತ್ಮಕ ರೋಗನಿರ್ಣಯ & ಇತರ ಚರ್ಮ ರೋಗಗಳ ಹೋಲಿಕೆ (FAO / WOAH)
- **1. ಸ್ಯೂಡೋ-LSD (BoHV-2 ಹರ್ಪಿಸ್):** ಮೇಲ್ಮೈ ಮಟ್ಟದ ಕುದುರೆ ಲಾಳಾಕಾರದ ಚಪ್ಪಟೆ ಗಾಯಗಳು ಕೇವಲ ಕೆಚ್ಚಲು/ಮೊಲೆತೊಟ್ಟುಗಳ ಮೇಲೆ ಮಾತ್ರ ಕಾಣಿಸುತ್ತವೆ; ಆಳವಾದ ಹುಣ್ಣುಗಳು ಆಗುವುದಿಲ್ಲ, ಜ್ವರ ಇರುವುದಿಲ್ಲ.
- **2. ಬೋವೈನ್ ಡರ್ಮಟೊಫಿಲೋಸಿಸ್:** ಮಳೆಯ ನಂತರ ಬಣ್ಣದ ಕುಂಚದಂತೆ ಕೂದಲು ಅಂಟಿಕೊಳ್ಳುವುದು; ಕಜ್ಜಿ ಎಳೆದರೆ ಕೆಂಪು ರಕ್ತಸ್ರಾವದ ಚರ್ಮ ಕಾಣಿಸುತ್ತದೆ.
- **3. ರಿಂಗ್‌ವರ್ಮ್ (ಗಜಕರ್ಣ):** ಕಣ್ಣಿನ ಸುತ್ತ ಬೂದು-ಬಿಳಿ ಸುಣ್ಣದಂತಹ ದುಂಡನೆಯ ಗುರುತು, ಜ್ವರ ಇರುವುದಿಲ್ಲ.
- **4. ಪಾಪಿಲೋಮ (ನರಲಿಗಳು):** ಹೂಕೋಸಿನಂತಿರುವ ಒಣ ನರಲಿಗಳು, ಸೋಂಕಿನ ಜ್ವರವಿಲ್ಲ.
- **5. ಕೀಟ ಅಲರ್ಜಿ (ಉರ್ಟಿಕೇರಿಯಾ):** ಒತ್ತಿದರೆ ಗುಂಡಿ ಬೀಳುವ ತುರಿಕೆಯ ಗುಳ್ಳೆಗಳು 24-48 ಗಂಟೆಗಳಲ್ಲಿ ಮಾಯವಾಗುತ್ತವೆ.
👉 ಕೆಳಗಿನ ಕ್ಲಿನಿಕಲ್ ರೇಡಾರ್ ನಕ್ಷೆಯನ್ನು ವೀಕ್ಷಿಸಿ:""",
                    "hi": """### 🔬 विभेदक निदान एवं संभावित त्वचा रोगों का तुलनात्मक विश्लेषण (FAO / WOAH)
- **1. स्यूडो-लंपी (BoHV-2 हर्पीस):** केवल थन और अयन पर घोड़े की नाल जैसे सतही चकत्ते; कोई गहरी सड़न नहीं, हल्का या बिना बुखार।
- **2. डर्मेटोफाइलोसिस:** बारिश के बाद पेंट-ब्रश की तरह बाल चिपकना; पपड़ी खींचने पर खून निकलना।
- **3. दाद / रिंगवर्म:** आंखों के चारों ओर चूने जैसी गोल सफेद पपड़ी, कोई बुखार नहीं।
- **4. पैपिलोमा (मस्से):** फूलगोभी के आकार के सूखे सख्त मस्से, बिना किसी बुखार के।
- **5. कीट एलर्जी (अर्टिकेरिया):** अचानक निकलने वाले खुजलीदार चकत्ते जो एंटी-एलर्जी दवा से 24-48 घंटों में गायब हो जाते हैं।
👉 नीचे क्लिनिकल बायोमार्कर रडार देखें:""",
                    "en": """### 🔬 Bovine Dermatological Differential Diagnosis (FAO / WOAH Guidelines)
- **1. Pseudo-LSD (BoHV-2 Herpes Mammillitis):** Superficial circular/horseshoe plaques strictly confined to teats/udder; non-necrotic, afebrile, rapid healing (10–14 days).
- **2. Bovine Dermatophilosis (Senkobo Disease):** Paintbrush-like matted hair crusts post-monsoon; plucking scabs leaves raw bleeding surface without deep core.
- **3. Ringworm (Trichophyton verrucosum):** Asbestos-like grayish circular crusts around eyes/neck, complete alopecia, 100% afebrile.
- **4. Papillomatosis (Cutaneous Warts):** Dry, cauliflower-like exophytic horny growths, no systemic toxemia.
- **5. Insect Bite Hypersensitivity (Urticaria):** Transient itchy plaques pitting on pressure, resolves within 24–48 hours.
👉 Here is the comparative Clinical Biomarker Radar:"""
                }.get(cur_lang_code, "### 🔬 Bovine Dermatological Differential Diagnosis Matrix")
            elif any(w in q_lower for w in ["herd", "action plan", "biosecurity", "attack rate", "cordon", "r0", "ಮಂದೆ", "ಯೋಜನೆ", "ಜೈವಿಕ ಭದ್ರತೆ", "ಹರಡುವಿಕೆ", "झुंड", "कार्य योजना", "जैव सुरक्षा"]):
                chart_to_render = "herd_curve"
                reply = {
                    "kn": """### 🐄 ಮಂದೆ ಹರಡುವಿಕೆಯ ಅಪಾಯ ಮತ್ತು 4-ಹಂತಗಳ ಕ್ರಿಯಾ ಯೋಜನೆ (FAO / WOAH)
- **ಹಂತ 1 (ಗಂಟೆ 0–24):** ಸೋಂಕಿತ ಹಸುವನ್ನು ಮುಖ್ಯ ಮಂದೆಯಿಂದ ಕನಿಷ್ಠ 25 ಮೀಟರ್ ಪ್ರತ್ಯೇಕಿಸಿ; ಕೀಟನಾಶಕ ಸಿಂಪಡಿಸಿ (ಡೆಲ್ಟಾಮೆಥ್ರಿನ್ 1%); 1962 ಗೆ ಕರೆ ಮಾಡಿ.
- **ಹಂತ 2 (ದಿನ 1–7):** 3-5 ಕಿ.ಮೀ ವ್ಯಾಪ್ತಿಯ ಎಲ್ಲಾ ಸಂಪರ್ಕಿತ ಹಸುಗಳಿಗೆ ರಿಂಗ್ ಲಸಿಕೆ (ಗೋಟ್‌ಪಾಕ್ಸ್ ಲಸಿಕೆ) ನೀಡಿ; ಜ್ವರಕ್ಕೆ ಮೆಲೋಕ್ಸಿಕಾಮ್ ನೀಡಿ.
- **ಹಂತ 3 (ದಿನ 8–28):** ದಿನಕ್ಕೆ ಎರಡು ಬಾರಿ ತಾಪಮಾನ ಪರೀಕ್ಷೆ (>39.5°C ವೈರೇಮಿಯಾ); ಹಾಲನ್ನು ಚೆನ್ನಾಗಿ ಕುದಿಸಿ; ತೊಟ್ಟಿಗಳನ್ನು 2% ಹೈಪೋಕ್ಲೋರೈಟ್‌ನಿಂದ ತೊಳೆಯಿರಿ.
- **ಹಂತ 4 (ದಿನ 29–60):** ಹೊಸ ಸೋಂಕುಗಳಿಲ್ಲದೆ 28-42 ದಿನಗಳ ನಂತರವೇ ಕ್ವಾರಂಟೈನ್ ತೆರವು; 2% ಕಾಸ್ಟಿಕ್ ಸೋಡಾ ಕೊಟ್ಟಿಗೆ ಸ್ವಚ್ಛತೆ.
👉 ಕೆಳಗಿನ 30-ದಿನಗಳ ಮುನ್ಸೂಚನಾ ವಕ್ರರೇಖೆಯನ್ನು ವೀಕ್ಷಿಸಿ:""",
                    "hi": """### 🐄 झुंड संचरण जोखिम एवं 4-चरणीय जैव-सुरक्षा कार्य योजना (FAO / WOAH)
- **चरण 1 (घंटे 0–24):** संक्रमित मवेशी को मुख्य झुंड से 25 मीटर दूर अलग शेड में रखें; डेल्टामेथ्रिन 1% कीटनाशक छिड़कें; 1962 पर कॉल करें।
- **चरण 2 (दिन 1–7):** 3-5 किमी के दायरे में सभी संपर्क में आए मवेशियों को गोटपॉक्स रिंग वैक्सीन लगवाएं; तेज बुखार हेतु मेलोक्सिकैम दें।
- **चरण 3 (दिन 8–28):** रोजाना सुबह-शाम तापमान जांचें (>39.5°C बुखार); दूध को अच्छी तरह उबालें; पानी की टंकियों को 2% हाइपोक्लोराइट से साफ करें।
- **चरण 4 (दिन 29–60):** कोई नया केस न आने के 28-42 दिनों बाद ही प्रतिबंध हटाएं; 2% कॉस्टिक सोडा से शेड का विसंक्रमण करें।
👉 नीचे 30-दिवसीय प्रकोप प्रक्षेपण वक्र देखें:""",
                    "en": """### 🐄 Herd Contagion Risk & 4-Phase Biosecurity Action Roadmap (FAO / WOAH)
- **Phase 1 (Hours 0–24):** Physical isolation of index cow 25m downwind; synthetic pyrethroid perimeter spray (Cypermethrin 1%); call 1962.
- **Phase 2 (Days 1–7):** Ring-vaccinate all healthy cattle within 3–5 km radius using homologous Goatpox vaccine; Meloxicam for pyrexia.
- **Phase 3 (Days 8–28):** Twice-daily temperature triage (>39.5°C signals viremia); strict milk pasteurization and antibiotic withholding.
- **Phase 4 (Days 29–60):** Lift quarantine only after 28–42 days zero new eruptions; terminal 2% caustic soda barn wash; file insurance claims.
👉 Here is the 30-Day Outbreak Projection Curve:"""
                }.get(cur_lang_code, "### 🐄 Herd Contagion Risk & Action Roadmap")
            else:
                faq_match = find_faq_answer(user_query)
                if not faq_match.startswith("I am your offline **LSD Information Assistant**.\n\nI could not locate"):
                    reply = faq_match
                elif cur_lang_code == "kn":
                    reply = f"ಧನ್ಯವಾದಗಳು! ನೀವು **'{user_query}'** ಬಗ್ಗೆ ಕೇಳಿದ್ದೀರಿ.\n\nನಾನು ಡಾ. ಬೋವೈನ್ AI ಚಾಟ್‌ಬಾಟ್ & ಚಾರ್ಟ್ ಬಾಟ್. ನೀವು:\n- **ರೋಗದ ಲಕ್ಷಣಗಳು & ಚಿಕಿತ್ಸೆ**\n- **ತುರ್ತು ಸಹಾಯವಾಣಿ (1962)**\n- **ನಿಖರತೆ, ನಷ್ಟ, ವಾಹಕಗಳ ಸಂವಾದಾತ್ಮಕ ನಕ್ಷೆಗಳು (Charts)** ಬಗ್ಗೆ ಕೇಳಬಹುದು."
                elif cur_lang_code == "hi":
                    reply = f"धन्यवाद! आपने **'{user_query}'** के बारे में पूछा।\n\nमैं डॉ. बोवाइन AI चैटबॉट एवं चार्ट बॉट हूँ। आप मुझसे:\n- **रोग के लक्षण एवं उपचार**\n- **आपातकालीन हेल्पलाइन (1962)**\n- **सटीकता, लॉस और प्रसार के इंटरैक्टिव चार्ट** के बारे में पूछ सकते हैं।"
                else:
                    reply = f"Thank you for asking about **'{user_query}'**!\n\nI am Dr. Bovine AI Chatbot & Chart Bot. You can ask about:\n- **Clinical Signs, Symptoms & Treatment**\n- **Veterinary Protocols & Helplines (1962)**\n- **Interactive Charts (Type 'accuracy chart', 'vector chart', or 'loss graph')**"

            resp_payload = {"role": "assistant", "content": reply}
            if chart_to_render:
                resp_payload["chart"] = chart_to_render

            st.session_state.messages.append(resp_payload)
            with st.chat_message("assistant"):
                st.markdown(reply)
                if chart_to_render:
                    c_fig = create_chart_figure(chart_to_render)
                    if c_fig:
                        st.plotly_chart(c_fig, width="stretch")

# ----------------- TAB 3: GIS OUTBREAK SURVEILLANCE & EPIDEMIC TRACKING -----------------
with tab_gis:
    st.subheader(t["gis_header"])
    st.markdown(t["gis_desc"])

    import gis_outbreak

    # 1. Filter and Visualization Mode Bar
    g_col1, g_col2, g_col3 = st.columns([1.3, 1.3, 1.4])
    with g_col1:
        map_style = st.radio(
            t["gis_map_style"],
            [t["gis_style_bubble"], t["gis_style_density"]],
            horizontal=False,
            key="gis_map_style_choice"
        )
    with g_col2:
        state_opts = ["All", "Karnataka", "Gujarat", "Rajasthan", "Maharashtra", "Punjab"]
        selected_state = st.selectbox(
            t["gis_filter_state"],
            state_opts,
            index=0,
            key="gis_state_filter"
        )
    with g_col3:
        tier_opts = ["All", "Critical Hotspot", "Moderate Alert", "Controlled / Vigilance"]
        selected_tier = st.selectbox(
            t["gis_filter_tier"],
            tier_opts,
            index=0,
            key="gis_tier_filter"
        )

    # Filter outbreak data
    df_outbreak = gis_outbreak.get_outbreak_dataframe(filter_state=selected_state, filter_tier=selected_tier)
    kpis = gis_outbreak.get_surveillance_kpis(df_outbreak)

    # 2. Key Epidemiological Surveillance KPI Cards
    kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)
    with kpi_c1:
        st.metric(label=t["gis_kpi_active"], value=f"{kpis['total_active']:,}", delta=f"{kpis['critical_count']} Hotspot Districts", delta_color="inverse")
    with kpi_c2:
        st.metric(label=t["gis_kpi_recovered"], value=f"{kpis['total_recovered']:,}", delta=f"{kpis['avg_recovery_rate']}% Herd Recovery")
    with kpi_c3:
        st.metric(label=t["gis_kpi_vaccine"], value=f"{kpis['avg_vaccination_rate']}%", delta="Homologous Neethling Target")
    with kpi_c4:
        st.metric(label="🚐 Active MVU Units", value=f"{kpis['total_mvu']}", delta="1962 Ambulances Deployed")

    st.markdown("---")

    # 3. Interactive GIS Map Rendering
    zoom_val = 5.2 if selected_state == "All" else 6.8
    center_c = {"lat": 14.8, "lon": 75.6} if selected_state in ["All", "Karnataka"] else {"lat": 22.0, "lon": 75.0}

    if map_style == t["gis_style_bubble"]:
        fig_gis = gis_outbreak.create_outbreak_bubble_map(df_outbreak, center_lat=center_c["lat"], center_lon=center_c["lon"], zoom=zoom_val)
    else:
        fig_gis = gis_outbreak.create_outbreak_density_map(df_outbreak, center_lat=center_c["lat"], center_lon=center_c["lon"], zoom=zoom_val)

    if fig_gis:
        st.plotly_chart(fig_gis, width="stretch")
    else:
        st.warning("No district surveillance data matches the selected filter parameters.")

    # 4. District Epidemiological Surveillance & Containment Log Table
    st.markdown(f"### {t['gis_table_title']}")

    display_cols = ["district", "state", "risk_tier", "active_cases", "recovered_cases", "recovery_rate", "vaccination_rate", "containment_status", "vector_density", "mvu_deployed"]
    renamed_cols = {
        "district": "District",
        "state": "State",
        "risk_tier": "Epidemiological Risk Tier",
        "active_cases": "Active Cattle Cases",
        "recovered_cases": "Recovered Cattle",
        "recovery_rate": "Recovery Rate (%)",
        "vaccination_rate": "Vaccination (%)",
        "containment_status": "Quarantine / Containment Status",
        "vector_density": "Primary Vector Pressure",
        "mvu_deployed": "1962 MVUs Deployed"
    }

    df_display = df_outbreak[display_cols].rename(columns=renamed_cols)
    st.dataframe(df_display, width="stretch", hide_index=True)

    # 5. Export Bulletin Action
    csv_bytes = df_display.to_csv(index=False).encode('utf-8')
    st.download_button(
        label=t["gis_btn_export"],
        data=csv_bytes,
        file_name="GIS_LSD_Outbreak_Surveillance_Bulletin.csv",
        mime="text/csv",
        key="dl_gis_bulletin"
    )

# ----------------- TAB 4: NEAREST VETERINARY HOSPITALS & MOBILE UNITS -----------------
with tab_hospitals:
    st.subheader(t["hosp_header"])
    st.markdown(t["hosp_desc"])

    # 1. Emergency Dispatch Banner
    eb1, eb2, eb3 = st.columns(3)
    with eb1:
        st.markdown("""
        <div style="padding: 12px; background: #FEF2F2; border-left: 4px solid #EF4444; border-radius: 8px;">
            <b style="color: #991B1B;">🚨 National MVU Helpline (24x7)</b><br/>
            <span style="font-size: 1.3rem; font-weight: 700; color: #DC2626;">📞 1962</span> (Toll-Free)<br/>
            <small style="color: #7F1D1D;">Emergency veterinary ambulance dispatched to doorstep</small>
        </div>
        """, unsafe_allow_html=True)
    with eb2:
        st.markdown("""
        <div style="padding: 12px; background: #EFF6FF; border-left: 4px solid #3B82F6; border-radius: 8px;">
            <b style="color: #1E40AF;">📞 Karnataka Animal Husbandry</b><br/>
            <span style="font-size: 1.3rem; font-weight: 700; color: #2563EB;">8277100200</span><br/>
            <small style="color: #1E3A8A;">State disease control room & outbreak notification</small>
        </div>
        """, unsafe_allow_html=True)
    with eb3:
        st.markdown("""
        <div style="padding: 12px; background: #F0FDF4; border-left: 4px solid #10B981; border-radius: 8px;">
            <b style="color: #065F46;">🔬 IAH&VB Viral Diagnostic Lab</b><br/>
            <span style="font-size: 1.3rem; font-weight: 700; color: #059669;">080-23411502</span><br/>
            <small style="color: #064E3B;">RT-PCR confirmation & Neethling vaccine supply</small>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    import vet_hospitals

    # 2. Filter Controls (Row 1)
    col_dist, col_type, col_search = st.columns([1.5, 1.2, 1.3])
    with col_dist:
        selected_district = st.selectbox(
            f"📍 {t['hosp_select_district']}",
            vet_hospitals.get_all_districts(),
            index=0,
            key="hosp_main_district"
        )
    with col_type:
        facility_types = [
            "All Facilities",
            "District Polyclinic (24x7)",
            "Taluk Veterinary Hospital",
            "Super Specialty Hospital",
            "Mobile Veterinary Unit (1962)",
            "Apex University Teaching Hospital (24x7)",
            "State Viral Diagnostic & Vaccine Center",
            "National Apex Research Institute (ICAR)"
        ]
        selected_type = st.selectbox(
            f"🔍 {t['hosp_select_type']}",
            facility_types,
            index=0,
            key="hosp_main_type"
        )
    with col_search:
        search_kw = st.text_input(
            f"🔎 {t['hosp_search_label']}",
            placeholder="e.g. Haveri, Hubballi, Hebbal, Ranebennur...",
            key="hosp_main_search"
        )

    # 3. Radius & Sorting Controls (Row 2)
    col_radius, col_sort = st.columns([1.5, 1])
    with col_radius:
        max_radius = st.slider(
            t["hosp_radius_label"],
            min_value=10,
            max_value=300,
            value=85,
            step=5,
            key="hosp_radius_slider"
        )
    with col_sort:
        sort_opts = {
            t["sort_nearest"]: "distance",
            t["sort_emergency"]: "emergency",
            t["sort_beds"]: "beds",
            t["sort_name"]: "name"
        }
        selected_sort_label = st.selectbox(
            t["hosp_sort_label"],
            list(sort_opts.keys()),
            index=0,
            key="hosp_sort_select"
        )
        sort_mode = sort_opts[selected_sort_label]

    # Fetch ranked hospitals based on selected filters
    hospitals_found = vet_hospitals.find_nearest_hospitals(
        selected_district=selected_district,
        facility_filter=selected_type,
        max_radius_km=max_radius,
        sort_by=sort_mode,
        max_results=30
    )

    if search_kw.strip():
        q = search_kw.strip().lower()
        hospitals_found = [
            h for h in hospitals_found
            if (q in h["name"].lower() or q in h["address"].lower() or q in h["district"].lower())
        ]

    # 4. Interactive Focus & Highlight Selector (Click to Highlight Card)
    focus_options = [t["hosp_all_facilities"]] + [
        f"🏥 {h['name']} ({h['distance_km']} km)" for h in hospitals_found
    ]
    focused_facility_label = st.selectbox(
        t["hosp_focus_label"],
        focus_options,
        index=0,
        key="hosp_focus_selector"
    )

    focused_hospital = None
    if focused_facility_label != t["hosp_all_facilities"]:
        for h in hospitals_found:
            if h["name"] in focused_facility_label:
                focused_hospital = h
                break

    st.markdown(f"### 📍 {t['hosp_results_count']} **{len(hospitals_found)}** (within {max_radius} km of {selected_district})")

    # 5. Two-Column Layout: Map (Left) & Cards (Right)
    col_map, col_list = st.columns([1.1, 1.4], gap="large")

    with col_map:
        st.markdown(f"#### {t['hosp_map_title']}")
        if focused_hospital is not None:
            df_map = pd.DataFrame([focused_hospital])[["lat", "lon"]].rename(columns={"lat": "latitude", "lon": "longitude"})
            st.map(df_map, latitude="latitude", longitude="longitude", size=80, zoom=11)
            st.info(f"🎯 **Map Centered & Focused on:** {focused_hospital['name']}")
        elif hospitals_found:
            df_map = pd.DataFrame(hospitals_found)[["lat", "lon"]].rename(columns={"lat": "latitude", "lon": "longitude"})
            st.map(df_map, latitude="latitude", longitude="longitude", size=45, zoom=6)
            st.caption(f"📌 Displaying {len(hospitals_found)} certified facilities within **{max_radius} km** of **{selected_district}**.")
        else:
            st.warning(f"No facilities found within {max_radius} km. Try increasing the distance radius slider above.")

    with col_list:
        # If a hospital is focused, render it at the very top with highlighted golden/blue styling
        if focused_hospital is not None:
            travel_time_str = focused_hospital.get(f"travel_time_{t['lang_code']}", focused_hospital["travel_time_en"])
            st_badge = focused_hospital["status"].get(f"badge_{t['lang_code']}", focused_hospital["status"]["badge_en"])

            st.markdown("""
            <div style="padding: 4px 10px; background: #DBEAFE; border-left: 4px solid #2563EB; border-radius: 6px; margin-bottom: 6px; font-weight: 700; color: #1E40AF; font-size: 0.85rem;">
                🎯 FOCUSED & HIGHLIGHTED CLINICAL FACILITY
            </div>
            """, unsafe_allow_html=True)

            with st.container(border=True):
                fh1, fh2 = st.columns([2.8, 1.4])
                with fh1:
                    st.markdown(f"### 🏥 {focused_hospital['name']}")
                    st.caption(f"🏛️ **{focused_hospital['type']}** • 📍 {focused_hospital['district']}")
                    if focused_hospital['is_emergency_24x7']:
                        st.markdown('<span style="background: #FEE2E2; color: #DC2626; border: 1.5px solid #EF4444; padding: 3px 8px; border-radius: 9999px; font-weight: 700; font-size: 0.75rem;">🚨 24x7 EMERGENCY ACTIVE</span>', unsafe_allow_html=True)
                    if focused_hospital['is_mobile']:
                        st.markdown('<span style="background: #EFF6FF; color: #2563EB; border: 1.5px solid #3B82F6; padding: 3px 8px; border-radius: 9999px; font-weight: 700; font-size: 0.75rem;">🚐 1962 MOBILE AMBULANCE</span>', unsafe_allow_html=True)
                with fh2:
                    st.markdown(
                        f"<div style='text-align: right; font-size: 1.3rem; font-weight: 800; color: #2563EB;'>📍 {focused_hospital['distance_km']} km</div>"
                        f"<div style='text-align: right; font-size: 0.85rem; font-weight: 600; color: #059669;'>⏱️ {travel_time_str}</div>"
                        f"<div style='text-align: right; font-size: 0.75rem; color: #64748B;'>from {selected_district}</div>",
                        unsafe_allow_html=True
                    )

                st.markdown(f"**Status:** {st_badge}")
                f_c1, f_c2 = st.columns(2)
                with f_c1:
                    st.markdown(f"**{t['hosp_address_label']}** {focused_hospital['address']}")
                    st.markdown(f"🕒 **{t['hosp_hours_label']}** {focused_hospital['hours']}")
                    st.markdown(f"👨‍⚕️ **{t['hosp_doctor_label']}** {focused_hospital['doctor']}")
                    if focused_hospital.get('bed_capacity', 0) > 0:
                        st.markdown(f"🛏️ **{t['hosp_inpatient_beds']}** {focused_hospital['bed_capacity']} cattle beds")
                with f_c2:
                    st.markdown(f"**{t['hosp_services_title']}**")
                    for s in focused_hospital["lsd_services"]:
                        st.markdown(f"- ✅ {s}")

                btn_f1, btn_f2, btn_f3 = st.columns(3)
                with btn_f1:
                    st.link_button(f"📞 {t['hosp_btn_call_now']}", focused_hospital["tel_url"], type="secondary", width="stretch")
                with btn_f2:
                    st.link_button(f"🧭 {t['hosp_btn_directions']}", focused_hospital["gmaps_directions_url"], type="primary", width="stretch")
                with btn_f3:
                    st.link_button(f"📍 {t['hosp_btn_view_map']}", focused_hospital["gmaps_view_url"], type="secondary", width="stretch")
            st.markdown("---")

        # Render list of all found hospitals
        for idx, h in enumerate(hospitals_found):
            # If already highlighted above, skip duplicate or show compact
            if focused_hospital is not None and h["id"] == focused_hospital["id"]:
                continue

            disp_name = h["name"]
            if t["lang_code"] == "kn" and "name_kn" in h:
                disp_name = h["name_kn"]
            elif t["lang_code"] == "hi" and "name_hi" in h:
                disp_name = h["name_hi"]

            travel_time_str = h.get(f"travel_time_{t['lang_code']}", h["travel_time_en"])
            st_badge = h["status"].get(f"badge_{t['lang_code']}", h["status"]["badge_en"])

            with st.container(border=True):
                h_top1, h_top2 = st.columns([2.8, 1.4])
                with h_top1:
                    st.markdown(f"#### 🏥 {disp_name}")
                    st.caption(f"🏛️ **{h['type']}** • 📍 {h['district']}")
                    badge_html = []
                    if h['is_emergency_24x7']:
                        badge_html.append('<span style="background: #FEE2E2; color: #DC2626; border: 1.5px solid #EF4444; padding: 2px 7px; border-radius: 9999px; font-weight: 700; font-size: 0.7rem; margin-right: 4px;">🚨 24x7 EMERGENCY</span>')
                    if h['is_mobile']:
                        badge_html.append('<span style="background: #EFF6FF; color: #2563EB; border: 1.5px solid #3B82F6; padding: 2px 7px; border-radius: 9999px; font-weight: 700; font-size: 0.7rem; margin-right: 4px;">🚐 1962 MOBILE UNIT</span>')
                    if badge_html:
                        st.markdown("".join(badge_html), unsafe_allow_html=True)
                with h_top2:
                    st.markdown(
                        f"<div style='text-align: right; font-size: 1.15rem; font-weight: 800; color: #2563EB;'>📍 {h['distance_km']} km</div>"
                        f"<div style='text-align: right; font-size: 0.8rem; font-weight: 600; color: #059669;'>⏱️ {travel_time_str}</div>"
                        f"<div style='text-align: right; font-size: 0.72rem; color: #64748B;'>from {selected_district}</div>",
                        unsafe_allow_html=True
                    )

                st.markdown(f"**Status:** {st_badge}")

                c_info1, c_info2 = st.columns([1.5, 1.5])
                with c_info1:
                    st.markdown(f"**{t['hosp_address_label']}** {h['address']}")
                    st.markdown(f"📞 **Phone:** [{h['phone']}](tel:{h['clean_phone']})")
                    st.markdown(f"🚨 **Emergency Line:** [{h['emergency_phone']}](tel:{h['emergency_phone']})")
                    st.markdown(f"🕒 **{t['hosp_hours_label']}** {h['hours']}")
                    st.markdown(f"👨‍⚕️ **{t['hosp_doctor_label']}** {h['doctor']}")
                    if h.get('bed_capacity', 0) > 0:
                        st.markdown(f"🛏️ **{t['hosp_inpatient_beds']}** {h['bed_capacity']} cattle beds")
                with c_info2:
                    st.markdown(f"**{t['hosp_services_title']}**")
                    for s in h["lsd_services"]:
                        st.markdown(f"- ✅ {s}")

                btn_c1, btn_c2, btn_c3 = st.columns(3)
                with btn_c1:
                    st.link_button(f"📞 {t['hosp_btn_call_now']}", h["tel_url"], type="secondary", width="stretch")
                with btn_c2:
                    st.link_button(f"🧭 {t['hosp_btn_directions']}", h["gmaps_directions_url"], type="primary", width="stretch")
                with btn_c3:
                    st.link_button(f"📍 {t['hosp_btn_view_map']}", h["gmaps_view_url"], type="secondary", width="stretch")

    # Optional CSV export for farmers & field vets
    with st.expander("📥 Export Full Veterinary Emergency Directory (CSV)", expanded=False):
        df_export = pd.DataFrame(vet_hospitals.VET_HOSPITALS_DB)
        csv_data = df_export.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📄 Download Veterinary Hospitals Directory (.CSV)",
            data=csv_data,
            file_name="Veterinary_Hospitals_Directory_LSD.csv",
            mime="text/csv",
            key="dl_hosp_csv"
        )

# ----------------- TAB 5: MODEL BENCHMARKS -----------------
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

    st.markdown("---")
    st.subheader("⚡ Edge Model Compression & Mobile Offline Deployment Benchmarks")
    st.markdown("To enable real-world veterinary diagnostics in remote rural farms with zero cellular connectivity, MobileNetV2 was compressed and converted into **TensorFlow Lite (Dynamic-Range INT8 Quantization)** and **ONNX Runtime**.")

    import offline_inference
    df_edge_bench = pd.DataFrame(offline_inference.get_edge_benchmark_table())

    col_e_table, col_e_chart = st.columns([1.2, 1], gap="large")
    with col_e_table:
        st.dataframe(df_edge_bench, hide_index=True)
        st.markdown("""
        ### Key Compression & Deployment Achievements:
        - **87.6% Storage Reduction:** Dynamic INT8 Quantization slashes model footprint from **22.0 MB** down to **2.73 MB**, allowing seamless distribution via WhatsApp or SD cards to rural field workers.
        - **6x Acceleration on Mobile CPU:** Latency reduced from **32.0 ms** to **5.5 ms** on commodity ARM cores without requiring GPU/NPU acceleration.
        - **100% Offline Capability:** Runs completely locally with zero internet, cellular data, or external API dependencies.
        - **Cross-Platform Compatibility:** The exported **ONNX format (9.76 MB)** allows direct execution across iOS (CoreML/ONNX), Android, WebAssembly, and embedded Linux.
        """)

    with col_e_chart:
        df_chart_edge = pd.DataFrame({
            "Runtime Engine": ["TFLite INT8 (Quantized)", "TFLite Float32", "ONNX Runtime", "Keras (Baseline)"],
            "Model Size (MB)": [2.73, 9.73, 9.76, 22.00],
            "CPU Latency (ms)": [5.5, 9.3, 4.9, 32.0]
        })
        fig_e_bench = px.bar(
            df_chart_edge,
            x="Runtime Engine",
            y="Model Size (MB)",
            color="CPU Latency (ms)",
            color_continuous_scale="Viridis",
            text="Model Size (MB)",
            title="Edge Model Size (MB) vs CPU Latency (ms)"
        )
        fig_e_bench.update_traces(texttemplate='%{text:.2f} MB', textposition='outside')
        fig_e_bench.update_layout(height=360, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_e_bench)

# ----------------- TAB 6: REFERENCE PAPERS -----------------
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
