"""
LSD Veterinary Information Assistant (Module 2) & Floating Corner Chatbot
==========================================================================
An offline + local LLM (Ollama) veterinary knowledge assistant for Lumpy Skin Disease (LSD).
Operates completely locally with zero cloud dependencies or external API keys.

Features:
- Connects directly to local Ollama LLMs (e.g., llama3.2, llama3, llama3.1) on http://127.0.0.1:11434.
- Deterministic offline FAQ fallback when Ollama is offline or not yet started.
- Interactive in-chat chart generation (model benchmarks, vector distributions, severity stages, herd curves).
- Floating corner small box widget anchored to the bottom-right corner of the screen.
- Explains MobileNetV2 architecture, 94.16% accuracy, Grad-CAM, and edge quantization.
- 24/7 National Emergency Helpline 1962.
"""

import json
import re
import urllib.request
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# 1. KNOWLEDGE BASE FOR LUMPY SKIN DISEASE
# ==========================================
FAQS = [
    {
        "id": "symptoms",
        "keywords": [
            "symptom", "symptoms", "sign", "signs", "skin nodule", "skin nodules", "nodule", "nodules",
            "fever", "lump", "lumps", "lesion", "lesions", "discharge", "salivation", "swelling",
            "clinical signs", "ರೋಗಲಕ್ಷಣಗಳು", "ಗಂಟುಗಳು", "ಜ್ವರ", "ಲಕ್ಷಣಗಳು", "लक्षण", "गांठें", "बुखार"
        ],
        "answer": """
**Common symptoms of Lumpy Skin Disease (LSD) include:**
- **High Fever:** Sudden body temperature rise exceeding 40°C–41.5°C (104°F–106.7°F).
- **Firm Skin Nodules:** Round, circumscribed cutaneous nodules (2 to 5 cm in diameter) over the head, neck, udder, scrotum, and limbs.
- **Swelling of Lymph Nodes:** Pronounced enlargement of superficial prescapular and precrural lymph nodes.
- **Reduced Appetite & Depression:** Reluctance to graze or feed.
- **Reduced Milk Production:** Sharp, acute drop in daily dairy yield.
- **Nasal & Eye Discharge:** Mucopurulent nasal discharges, lacrimation (teary eyes), and excessive salivation.

*Contact a veterinarian or call emergency helpline 1962 if you notice these symptoms.*
        """
    },
    {
        "id": "spread",
        "keywords": [
            "spread", "transmission", "transmit", "how transmitted", "how it spreads", "vectors", 
            "vector", "insects", "mosquitoes", "mosquito", "flies", "fly", "ticks", "tick",
            "stomoxys", "ಹರಡುವಿಕೆ", "ವಾಹಕಗಳು", "ನೊಣ", "ಸೊಳ್ಳೆ", "ಪ್ರಸರಣ", "प्रसार", "कैसे फैलता है", "मक्खी", "मच्छर"
        ],
        "answer": """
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
        """
    },
    {
        "id": "prevention",
        "keywords": [
            "prevention", "prevent", "control", "protect cattle", "biosecurity", "hygiene", 
            "disinfection", "quarantine", "ನಿಯಂತ್ರಣ", "ತಡೆಗಟ್ಟುವುದು", "ರಕ್ಷಣೆ", "ತಡೆಗಟ್ಟುವಿಕೆ", "रोकथाम", "बचाव", "सुरक्षा"
        ],
        "answer": """
**Prevention and Biosecurity Measures:**
1. **Quarantine:** Immediately isolate newly arrived or suspected cattle for a minimum of 28 to 42 days.
2. **Vector Repellents:** Spray animal sheds and dung heaps with synthetic pyrethroids (Cypermethrin, Deltamethrin 1%) or apply topical Neem oil.
3. **Movement Restrictions:** Halt livestock transit, cattle fairs, and inter-herd movement from infected outbreak zones.
4. **Shed Hygiene:** Disinfect cattle housing daily with 2% sodium hydroxide (caustic soda), 2% Virkon, or 2% sodium hypochlorite.
5. **Sterile Needles:** Always use single-use sterile hypodermic needles for every animal.
6. **Prompt Reporting:** Call the 24x7 livestock emergency hotline **1962** upon observing cutaneous lumps.
        """
    },
    {
        "id": "vaccine",
        "keywords": [
            "vaccine", "vaccination", "vaccinate", "goat pox", "lumpy-provacind", "neethling", 
            "shield", "ಲಸಿಕೆ", "ವ್ಯಾಕ್ಸಿನೇಷನ್", "ಲಸಿಕೆಗಳು", "टीका", "टीकाकरण", "वैक्सीन"
        ],
        "answer": """
**Vaccination Protocol:**
- **Homologous Live Attenuated Vaccine:** *Lumpi-ProVacInd* (developed by ICAR-NRCE/IVRI) or Neethling strain vaccine provides homologous, long-lasting immunity.
- **Heterologous Goat Pox Vaccine:** Uttarkashi / Romanian strain goat pox vaccine at 10x dosage is officially authorized by the Department of Animal Husbandry & Dairying (DAHD) across India.
- **Ring Vaccination:** Vaccinate all healthy cattle within a 5 km to 10 km containment perimeter around active infection clusters.
- **Calves:** Vaccinate calves aged 3 to 4 months; annual booster revaccination is recommended.
        """
    },
    {
        "id": "what_is_lsd",
        "keywords": [
            "what is lsd", "lumpy skin disease", "about lsd", "cause of lsd", "etiology", 
            "capripoxvirus", "neethling virus", "ಎಲ್ಎಸ್ಡಿ ಎಂದರೇನು", "ಚರ್ಮ ಗಂಟು ರೋಗ", "ಲಂಪಿ ರೋಗ", "लंपी क्या है", "लंपी त्वचा रोग"
        ],
        "answer": """
**What is Lumpy Skin Disease (LSD)?**
- **Etiology:** LSD is an acute to subacute contagious viral dermatosis affecting cattle and water buffaloes.
- **Pathogen:** Caused by the **Lumpy Skin Disease Virus (LSDV)**, a double-stranded DNA virus belonging to the *Capripoxvirus* genus within the *Poxviridae* family.
- **Economic Impact:** Characterized by severe economic devastation including abrupt milk yield cessation, permanent hide/leather downgrading, deep necrotic cutaneous sitfasts, emaciation, and abortion in pregnant cows.
- **Zoonotic Risk:** LSD is **NOT zoonotic** — it cannot transmit to humans.
        """
    },
    {
        "id": "ai_system",
        "keywords": [
            "how ai works", "how does ai work", "mobilenetv2", "gradcam", "grad-cam", "deep learning", 
            "accuracy", "detection system", "quantization", "tflite", "onnx", "edge ai",
            "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ", "ಎಐ ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ", "ಮಾಡಲ್", "एआई कैसे काम करता है", "मॉडल"
        ],
        "answer": """
**Our Deep Learning Diagnostic Architecture:**
- **Core Neural Backbone:** Transfer learning on **MobileNetV2**, achieving **94.16% test accuracy** and low cross-entropy test loss (**0.1671**).
- **Explainable AI (Grad-CAM):** Gradient-weighted Class Activation Mapping computes gradients relative to final convolutional layers (`out_relu`), overlaying heatmaps to highlight exact nodular dermis lesions.
- **Edge AI Model Quantization:** Compressed using TensorFlow Lite INT8 quantization from 22.0 MB down to **2.73 MB** (87.6% size reduction), enabling instant **5.5 ms** CPU inference completely offline on field tablets.
- **ONNX Runtime Support:** 9.76 MB cross-platform runtime for instant field edge triage.
        """
    },
    {
        "id": "treatment",
        "keywords": [
            "treatment", "treat", "cure", "medicine", "drugs", "antibiotics", "supportive care",
            "meloxicam", "wound care", "iodine", "ಚಿಕಿತ್ಸೆ", "ಔಷಧಿ", "ಗುಣಪಡಿಸುವುದು", "ಇಲಾಜು", "इलाज", "उपचार", "दवा"
        ],
        "answer": """
**Clinical Supportive Treatment:**
*Note: Because LSD is viral, there is no direct antiviral drug. Therapy is supportive and symptomatic:*
1. **Antipyretics / Anti-inflammatory:** Administer Meloxicam (0.5 mg/kg body weight) or Flunixin meglumine to relieve fever and systemic pain.
2. **Secondary Bacterial Prevention:** Long-Acting Oxytetracycline (20 mg/kg deep IM) or Ceftiofur sodium for 3 to 5 days.
3. **Topical Wound Dressing:** Wash open ulcers with 1:1000 potassium permanganate solution; apply 5% Povidone-iodine ointment and fly-repellent sprays (Charminar / Topicure).
4. **Immune Boosters:** Parenteral Vitamin A, D3, E, Biotin, and Selenium to hasten epidermal re-epithelialization.
        """
    },
    {
        "id": "helpline",
        "keywords": [
            "helpline", "emergency", "phone number", "contact", "1962", "ambulance", "hospital",
            "ಸಹಾಯವಾಣಿ", "ತುರ್ತು", "ದೂರವಾಣಿ", "ಹೆಲ್ಪ್‌ಲೈನ್", "ಆಸ್ಪತ್ರೆ", "हेल्पलाइन", "आपातकालीन", "फोन नंबर", "अस्पताल"
        ],
        "answer": """
**Emergency Veterinary Helplines:**
- **National Toll-Free 24x7 Livestock Emergency Ambulance:** 📞 **1962** (Doorstep Mobile Veterinary Unit).
- **Karnataka Animal Husbandry Helpline:** 📞 **8277100200** / 1800-425-0012.
- **National Emergency Response Support:** 📞 **112**.
- *Use the '🏥 Nearest Veterinary Hospital' tab in the navigation bar to locate GPS coordinates and direct turn-by-turn routes to nearby polyclinics.*
        """
    }
]

# ==========================================
# 2. OLLAMA LOCAL LLM INTEGRATION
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
    timeout: int = 15
) -> tuple[str, str]:
    """
    Queries local Ollama LLM with domain context.
    Falls back seamlessly to deterministic offline FAQ if Ollama is unreachable.
    Returns: (response_text, 'ollama' | 'offline_kb')
    """
    system_prompt = f"""You are Dr. Bovine AI, an expert veterinary clinical assistant specializing in cattle healthcare, epidemiology, and Lumpy Skin Disease (LSD, Capripoxvirus, Neethling strain).
Always provide clinically sound, helpful, structured, and compassionate guidance to dairy farmers and field veterinarians.
Core Clinical Facts:
- LSD is caused by Capripoxvirus and transmitted mechanically by stable flies (Stomoxys calcitrans), mosquitoes (Aedes/Culex), and ticks.
- Key signs: acute fever (>40°C), circular cutaneous nodules (2-5 cm), sitfast necrosis, enlarged prescapular lymph nodes, milk drop.
- AI Model: Fine-tuned MobileNetV2 reaching 94.16% test accuracy, compressed via INT8 quantization to 2.73 MB (5.5 ms CPU latency) for 100% offline field triage.
- 24/7 National Emergency Livestock Ambulance: 1962 (Toll-Free).
When the user asks for charts, briefly explain the data and state that the visual chart is rendered below your response.
Respond in {'Kannada (ಕನ್ನಡ)' if lang == 'kn' else 'Hindi (हिन्दी)' if lang == 'hi' else 'English'}. Keep your response concise, clear, and easy to read."""

    messages = [{"role": "system", "content": system_prompt}]
    if history:
        for h in history[-4:]:
            messages.append({"role": h.get("role", "user"), "content": h.get("content", "")})
    messages.append({"role": "user", "content": prompt})

    try:
        payload = json.dumps({
            "model": model,
            "messages": messages,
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
    except Exception as e:
        # Fallback to local knowledge base
        pass

    # Offline knowledge base fallback
    return find_faq_answer(prompt), "offline_kb"


def find_faq_answer(query: str) -> str:
    """Finds the most appropriate offline FAQ response using keyword scoring."""
    q_clean = re.sub(r"[^\w\s]", "", query.lower())
    q_words = set(q_clean.split())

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
            specific_clues = ["symptom", "vaccine", "spread", "prevent", "treat", "cure", "ai", "gradcam", "helpline", "1962", "ಲಕ್ಷಣ", "ಲಸಿಕೆ", "ಚಿಕಿತ್ಸೆ", "लक्षण", "टीका", "इलाज"]
            if any(clue in q_clean for clue in specific_clues):
                score = 1

        if score > 0:
            faq_scores[faq_id] = score

    if faq_scores:
        best_id = max(faq_scores, key=faq_scores.get)
        for faq in FAQS:
            if faq["id"] == best_id:
                return faq["answer"].strip()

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
# 3. IN-CHAT CHART RENDERERS
# ==========================================
def render_in_chat_chart(chart_type: str):
    """Renders visual interactive Plotly figures inside the small chat window."""
    import pandas as pd

    if chart_type == "models":
        df = pd.DataFrame({
            "Architecture": ["MobileNetV2", "DenseNet-121", "Xception", "VGG19", "InceptionV3", "ResNet50"],
            "Accuracy": [94.16, 93.43, 91.97, 89.78, 86.13, 60.58],
            "Latency": ["5.5 ms", "18.2 ms", "24.1 ms", "42.0 ms", "28.5 ms", "31.2 ms"]
        })
        fig = px.bar(
            df, x="Accuracy", y="Architecture", orientation="h",
            text="Accuracy", color="Accuracy",
            color_continuous_scale="Blues",
            title="📊 CNN Accuracy Comparison (%)"
        )
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=10), font=dict(size=10), showlegend=False)
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="inside")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "vectors":
        df = pd.DataFrame({
            "Vector": ["Stable Flies (Stomoxys)", "Mosquitoes (Aedes)", "Ticks (Rhipicephalus)", "Direct Contact"],
            "Share": [52, 28, 14, 6]
        })
        fig = px.pie(
            df, names="Vector", values="Share",
            color_discrete_sequence=["#EF4444", "#F59E0B", "#3B82F6", "#94A3B8"],
            title="🥧 LSD Vector Distribution (%)"
        )
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=10), font=dict(size=10))
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "severity":
        df = pd.DataFrame({
            "Stage": ["Grade 0: Normal", "Grade 1: Mild", "Grade 2: Moderate", "Grade 3: Severe"],
            "Dermis Burden (%)": [0, 12, 28, 45],
            "Quarantine (Days)": [0, 21, 28, 42]
        })
        fig = px.bar(
            df, x="Stage", y="Quarantine (Days)", text="Quarantine (Days)",
            color="Stage", color_discrete_sequence=["#10B981", "#3B82F6", "#F59E0B", "#EF4444"],
            title="🩺 Clinical Quarantine Roadmap (Days)"
        )
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=10), font=dict(size=10), showlegend=False)
        fig.update_traces(texttemplate="%{text} Days", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "herd":
        days = list(range(1, 31))
        unmitigated = [round(74 / (1 + 2.718 ** (-0.22 * (d - 12))), 1) for d in days]
        mitigated = [round(18 / (1 + 2.718 ** (-0.28 * (d - 6))), 1) for d in days]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=days, y=unmitigated, mode="lines", name="Unmitigated (74%)", line=dict(color="#EF4444", width=2.5)))
        fig.add_trace(go.Scatter(x=days, y=mitigated, mode="lines", name="Mitigated (18%)", line=dict(color="#10B981", width=2.5)))
        fig.update_layout(
            title="🐄 30-Day Herd Attack Projection (%)",
            height=260, margin=dict(l=10, r=10, t=35, b=10),
            font=dict(size=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)


# ==========================================
# 4. FLOATING RIGHT-CORNER CHATBOT WIDGET
# ==========================================
def render_floating_corner_chatbot(key_prefix: str = "floating_ollama_bot", lang: str = "en"):
    """
    Renders a floating bottom-right corner action button and slide-out popover window.
    Connects to local LLM (Ollama) with natural language Q&A and in-chat Plotly charts.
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

    # Initialize chat session state
    hist_key = f"{key_prefix}_history"
    if hist_key not in st.session_state:
        st.session_state[hist_key] = [
            {
                "role": "assistant",
                "content": (
                    "👋 **Hello! I am Dr. Bovine AI & Chart Bot.**\n\n"
                    "Ask me any question about cattle health, Lumpy Skin Disease, vaccines, or "
                    "request visual charts (e.g. *'Show accuracy chart'*, *'Plot vector distribution'*)."
                ),
                "chart": None
            }
        ]

    # Render floating popover
    with st.popover("💬 Dr. Bovine AI (Ollama)", use_container_width=False):
        # 1. Header with Model Selector & Status Dot
        ollama_models = get_ollama_models()
        is_ollama_active = len(ollama_models) > 0

        col_h1, col_h2 = st.columns([2.5, 1.5])
        with col_h1:
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; gap:8px;">
                    <div style="font-size:1.15rem; font-weight:700; color:#1E293B;">Dr. Bovine AI & Chart Bot</div>
                    <span style="display:inline-block; width:9px; height:9px; border-radius:50%; background:{'#10B981' if is_ollama_active else '#F59E0B'};" title="{'Ollama Active' if is_ollama_active else 'Offline KB Mode'}"></span>
                </div>
                <div style="font-size:0.75rem; color:#64748B;">
                    {'🦙 Powered by local Ollama LLM' if is_ollama_active else '📶 Offline Veterinary Knowledge Base'}
                </div>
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

        st.divider()

        # 2. Quick Prompts
        st.caption("⚡ Quick Questions & Charts:")
        q_cols = st.columns(4)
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
                ans, _ = query_ollama_or_faq(clicked_query, model=active_model, history=st.session_state[hist_key], lang=lang)
            else:
                ans = find_faq_answer(clicked_query)
            st.session_state[hist_key].append({"role": "assistant", "content": ans, "chart": clicked_chart})
            st.rerun()

        # 3. Message Stream
        message_container = st.container(height=300)
        with message_container:
            for m in st.session_state[hist_key]:
                avatar = "🐄" if m["role"] == "assistant" else "🧑‍🌾"
                with st.chat_message(m["role"], avatar=avatar):
                    st.markdown(m["content"])
                    if m.get("chart"):
                        render_in_chat_chart(m["chart"])

        # 4. User Question Input
        user_query = st.chat_input("Ask any question or request a chart...", key=f"{key_prefix}_input")
        if user_query:
            # Detect chart intent
            detected_chart = None
            q_lower = user_query.lower()
            if any(k in q_lower for k in ["chart", "graph", "plot", "accuracy", "benchmark", "accuracy chart", "ನಕ್ಷೆ", "चार्ट"]):
                if any(k in q_lower for k in ["vector", "fly", "mosquito", "tick", "spread"]):
                    detected_chart = "vectors"
                elif any(k in q_lower for k in ["severity", "stage", "grade"]):
                    detected_chart = "severity"
                elif any(k in q_lower for k in ["herd", "biosecurity", "projection", "plan"]):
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
                    lang=lang
                )
            else:
                reply = find_faq_answer(user_query)

            st.session_state[hist_key].append({"role": "assistant", "content": reply, "chart": detected_chart})
            st.rerun()


# ==========================================
# 5. STANDALONE MODULE TEST HARNESS
# ==========================================
def render_lsd_chatbot(key_prefix: str = "lsd_offline_bot"):
    """Original full-page layout for testing chatbot.py standalone."""
    st.markdown("""
    <div style="background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%); padding: 18px 24px; border-radius: 12px; color: white; margin-bottom: 16px;">
        <div style="display: flex; align-items: center; justify-content: space-between;">
            <div>
                <span style="background: #3B82F6; color: white; padding: 4px 10px; border-radius: 14px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.5px;">STANDALONE MODULE</span>
                <h3 style="margin: 6px 0 2px 0; color: #FFFFFF; font-size: 1.4rem;">💬 LSD Veterinary Information Assistant</h3>
                <p style="margin: 0; color: #94A3B8; font-size: 0.88rem;">Local Ollama LLM + Offline Knowledge Assistant • Zero Cloud Dependencies</p>
            </div>
            <div style="text-align: right; font-size: 0.8rem; color: #10B981; font-weight: 600;">
                🟢 Ready
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    render_floating_corner_chatbot(key_prefix=key_prefix)


if __name__ == "__main__":
    st.set_page_config(page_title="LSD Information Assistant", page_icon="💬", layout="wide")
    st.title("🐄 Lumpy Skin Disease Information Assistant")
    render_lsd_chatbot(key_prefix="standalone_main")
