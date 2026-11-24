"""
LSD Veterinary Information Assistant (Module 2)
================================================
An offline, retrieval-based veterinary knowledge assistant for Lumpy Skin Disease (LSD).
Operates completely locally with zero internet, API keys, or external cloud dependencies.

Features:
- Answers foundational questions on LSD etiology, symptoms, transmission, prevention, and treatment.
- Explains the deep learning AI detection system (MobileNetV2, Grad-CAM, and edge quantization).
- Provides emergency contact helplines (1962) and biosecurity protocols.
- Runs 100% offline within Streamlit.
"""

import re
import streamlit as st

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
  - Mosquitoes (*Aedes aegypti*, *Culex*) (~28% transmission contribution).
  - Ticks (*Rhipicephalus*, *Amblyomma*).
- **Direct Contact:** Contact with skin nodule exudates, scab crusts, saliva, and nasal secretions.
- **Contaminated Equipment & Fomites:** Shared feeding troughs, unpasteurized buckets, and unsterilized needles.
- **Venereal & In-Utero:** Infected bull semen and transplacental transmission to calves.

*Vector control, barn sanitation, and immediate biosecurity isolation are critical for reducing transmission.*
        """
    },
    {
        "id": "prevention",
        "keywords": [
            "prevention", "prevent", "control", "protect cattle", "biosecurity", "measures", "sanitize",
            "disinfect", "ತಡೆಗಟ್ಟುವಿಕೆ", "ನಿಯಂತ್ರಣ", "ಜೈವಿಕ ಭದ್ರತೆ", "ರಕ್ಷಣೆ", "रोकथाम", "बचाव", "सुरक्षा"
        ],
        "answer": """
**Prevention and Control Measures:**
1. **Vaccination:** Follow veterinary vaccination recommendations with homologous or goatpox vaccines before fly-breeding seasons.
2. **Vector Control:** Spray cattle sheds, standing pools, and manure piles with pyrethroid repellents (Deltamethrin/Cypermethrin) or neem formulations.
3. **Strict Isolation:** Immediately isolate suspected or infected cattle at least 25 to 50 meters away in a separate shelter.
4. **Maintain Clean Sheds:** Disinfect stalls, gutters, and watering troughs with 2% sodium hypochlorite, 2% caustic soda, or Virkon-S.
5. **Avoid Sharing Equipment:** Never reuse needles, halters, or feeding gear across different animals.
6. **Notify Authorities:** Contact your local veterinary officer or dial **1962** immediately upon detecting symptoms.
        """
    },
    {
        "id": "vaccine",
        "keywords": [
            "vaccine", "vaccination", "vaccinate", "shot", "goat pox", "lumpi-pro-vacind", "neethling",
            "ಲಸಿಕೆ", "ಲಸಿಕಾಕರಣ", "ಕುರಿ ಸಿಡುಬು ಲಸಿಕೆ", "टीका", "टीकाकरण", "गोटपॉक्स", "वैक्सीन"
        ],
        "answer": """
**LSD Vaccination Information:**
- **Available Vaccines:**
  - **Homologous Live-Attenuated Vaccine:** LSDV-specific strains (e.g., *Lumpi-ProVacInd* developed by ICAR-NRCE / IVRI) providing durable protective immunity.
  - **Heterologous Goat Pox Vaccine:** Live-attenuated Goatpox virus (Uttarkashi strain, administered at a high titer 3ml dose) offering robust cross-protection against capripoxviruses.
- **Administration Schedule:** Annual prophylactic vaccination given subcutaneously 3–4 weeks prior to monsoon and high-vector seasons.
- **Eligible Cattle:** Healthy calves above 4 months of age and non-pregnant/early-gestation adult cattle.
- *Caution: Never vaccinate actively febrile cattle or cattle showing eruptive lesions.*
        """
    },
    {
        "id": "ai",
        "keywords": [
            "ai detection", "ai system", "how ai works", "mobilenetv2", "gradcam", "grad-cam", 
            "model accuracy", "how does the model work", "explain model", "detection system", 
            "deep learning", "cnn", "artificial intelligence", "ತಂತ್ರಜ್ಞಾನ", "ಎಐ", "ಮಾದರಿ ನಿಖರತೆ",
            "AI कैसे काम करता है", "मॉडल सटीकता", "डीप लर्निंग"
        ],
        "answer": """
**How our AI Detection System Works:**
- **Deep Convolutional Architecture:** Built upon a fine-tuned **MobileNetV2** deep neural network utilizing depthwise separable convolutions to maintain high precision while preserving a lightweight parameter footprint (~2.2M parameters).
- **Benchmark Diagnostic Accuracy:** Achieves **94.16% test classification accuracy** with a minimal test loss of **0.1671**, outperforming bulkier models like VGG19 (89.78%) and ResNet50 (60.58%).
- **Explainability via Grad-CAM:** Employs *Gradient-weighted Class Activation Mapping* on feature extractor layer `out_relu` to generate thermal activation heatmaps that highlight the exact bovine dermatological nodules guiding the prediction.
- **100% Offline Edge Quantization:** Quantized to **TensorFlow Lite INT8 (2.73 MB, 87.6% compression)** and **ONNX (9.76 MB)** for sub-6ms offline execution on smartphones with zero internet or cloud API access.
        """
    },
    {
        "id": "treatment",
        "keywords": [
            "treatment", "cure", "medicine", "medication", "how to treat", "care", "supportive care",
            "therapy", "ಚಿಕಿತ್ಸೆ", "ಔಷಧ", "ಆರೈಕೆ", "ಇಲಾಜು", "इलाज", "दवा", "उपचार", "देखभाल"
        ],
        "answer": """
**Treatment Protocols (Symptomatic & Supportive Care):**
*Note: Because LSD is viral, no specific direct antiviral cure exists. Treatment focuses on supportive care and preventing secondary complications:*

1. **Quarantine:** Immediately isolate the affected animal to prevent transmission.
2. **Anti-inflammatory Therapy:** Administer veterinary NSAIDs (Meloxicam 0.5 mg/kg or Flunixin meglumine) to alleviate high pyrexia and systemic pain.
3. **Secondary Bacterial Prophylaxis:** Broad-spectrum antibiotics (such as Oxytetracycline LA or Ceftiofur) under veterinary prescription to prevent bacterial wound complications and pneumonia.
4. **Topical Wound Dressing:** Apply 5% Povidone-iodine antiseptic and fly-repellent sprays or ointments on ruptured skin nodules.
5. **Nutritional & Electrolyte Support:** Provide clean drinking water, electrolytes, soft nutritious green fodder, and multivitamin supplements (Vitamins A, D3, E, and B-complex).
        """
    },
    {
        "id": "helpline",
        "keywords": [
            "emergency helpline", "helpline", "1962", "veterinarian", "doctor", "hospital", 
            "ambulance", "phone", "contact", "emergency", "ಸಹಾಯವಾಣಿ", "ವೈದ್ಯರು", "ಆಸ್ಪತ್ರೆ", 
            "ಹೆಲ್ಪ್‌ಲೈನ್", "हेल्पलाइन", "डॉक्टर", "अस्पताल", "आपातकालीन"
        ],
        "answer": """
**Emergency Helplines & Veterinary Services:**
- **National Livestock Emergency Helpline (India):** Dial **1962** (24x7 Toll-Free Doorstep Veterinary Ambulance & Clinical Triage).
- **Karnataka State Animal Husbandry Control Room:** `8277100200`
- **DAHD Central Livestock Control Cell:** `011-23384190`
- **Immediate Steps:**
  1. Isolate the affected cow immediately.
  2. Record rectal temperature.
  3. Dial 1962 or navigate to the **'🏥 Nearest Veterinary Hospital'** tab in this platform for turn-by-turn clinic GPS navigation.
        """
    },
    {
        "id": "what_is_lsd",
        "keywords": [
            "what is lsd", "lumpy skin disease", "about lsd", "what is lumpy", "explain lsd", 
            "lsd meaning", "what is this disease", "ಚರ್ಮ ಗಂಟು ರೋಗ ಎಂದರೇನು", "ಲಂಪಿ ರೋಗ ಎಂದರೇನು", 
            "ಲಂಪಿ ರೋಗ", "लंपी रोग क्या है", "लंपी स्किन डिजीज"
        ],
        "answer": """
**Lumpy Skin Disease (LSD)** is an infectious viral disease that mainly affects cattle and water buffaloes.

- **Etiology:** It is caused by the **Lumpy Skin Disease Virus (LSDV)**, a double-stranded DNA virus belonging to the *Capripoxvirus* genus (*Poxviridae* family).
- **Clinical Presentation:** It causes firm skin nodules (2–5 cm diameter), high fever, enlarged lymph nodes, reduced milk production, and systemic complications.
- **Transmission:** Primarily transmitted by blood-feeding insect vectors (stable flies, mosquitoes, and ticks).
- **Management:** Contained through preventative vaccination, biosecurity, vector management, and supportive veterinary care.
        """
    }
]

# ==========================================
# 2. KEYWORD RETRIEVAL LOGIC (100% OFFLINE)
# ==========================================
def find_faq_answer(user_query: str) -> str:
    """
    Matches the user query against the offline knowledge base.
    Prioritizes specific clinical and system intents before generic queries.
    Requires zero external API calls or internet connection.
    """
    if not user_query or not user_query.strip():
        return "Please ask a question about Lumpy Skin Disease or our AI detection system."

    q_clean = user_query.lower().strip()
    q_tokens = set(re.findall(r'\b\w+\b', q_clean))

    # Intent Scoring Dictionary
    faq_scores = {}

    for faq in FAQS:
        score = 0
        faq_id = faq["id"]

        for kw in faq["keywords"]:
            kw_clean = kw.lower().strip()
            # Exact substring match (e.g. "what are the symptoms", "vaccine", "ai detection")
            if kw_clean in q_clean:
                # Give higher weight to longer and more specific keywords
                score = max(score, len(kw_clean) * 3)
            else:
                # Token overlap
                kw_tokens = set(re.findall(r'\b\w+\b', kw_clean))
                overlap = len(kw_tokens.intersection(q_tokens))
                if overlap > 0:
                    score = max(score, overlap * 2)

        # Deprioritize generic "what is lsd" when specific clinical keywords (symptoms, vaccine, ai, spread) are present
        if faq_id == "what_is_lsd" and score > 0:
            # Check if any specific keyword exists
            specific_clues = ["symptom", "sign", "spread", "transmi", "vector", "vaccin", "prevent", "treat", "cure", "ai", "model", "helpline", "1962"]
            if any(clue in q_clean for clue in specific_clues):
                score = 1  # reduce generic score so specific intent wins

        if score > 0:
            faq_scores[faq_id] = score

    if faq_scores:
        best_id = max(faq_scores, key=faq_scores.get)
        for faq in FAQS:
            if faq["id"] == best_id:
                return faq["answer"].strip()

    # Fallback response
    return (
        "I am your offline **LSD Information Assistant**.\n\n"
        "I could not locate an exact match for your question in our offline knowledge base.\n\n"
        "**You can ask me about:**\n"
        "- *What is Lumpy Skin Disease (LSD)?*\n"
        "- *What are the common symptoms of LSD?*\n"
        "- *How does LSD spread and what are the vectors?*\n"
        "- *What prevention and biosecurity measures should I take?*\n"
        "- *What are the vaccination recommendations?*\n"
        "- *How does our AI detection system (MobileNetV2 & Grad-CAM) work?*\n"
        "- *What supportive treatment and care should be given?*\n"
        "- *What is the emergency helpline number (1962)?*\n\n"
        "*(For definitive medical treatment, always consult a registered veterinary practitioner.)*"
    )


# ==========================================
# 3. STREAMLIT CHATBOT UI COMPONENT
# ==========================================
def render_lsd_chatbot(key_prefix: str = "lsd_offline_bot"):
    """
    Renders the standalone LSD Information Assistant component.
    Can be placed at the bottom of app.py or embedded in a tab.
    """
    st.markdown("""
    <div style="background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%); padding: 18px 24px; border-radius: 12px; color: white; margin-bottom: 16px;">
        <div style="display: flex; align-items: center; justify-content: space-between;">
            <div>
                <span style="background: #3B82F6; color: white; padding: 4px 10px; border-radius: 14px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.5px;">MODULE 2: INFORMATION ASSISTANT</span>
                <h3 style="margin: 6px 0 2px 0; color: #FFFFFF; font-size: 1.4rem;">💬 LSD Veterinary Information Assistant</h3>
                <p style="margin: 0; color: #94A3B8; font-size: 0.88rem;">100% Offline Retrieval-Based Knowledge Assistant & AI Guide • Zero API Keys Required</p>
            </div>
            <div style="text-align: right; font-size: 0.8rem; color: #10B981; font-weight: 600;">
                🟢 Offline Mode Active
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Session state initialization for message history
    history_key = f"{key_prefix}_history"
    if history_key not in st.session_state:
        st.session_state[history_key] = [
            {
                "role": "assistant",
                "content": (
                    "👋 **Hello! Welcome to the LSD Information Assistant.**\n\n"
                    "I operate **100% offline** without any internet connection or external API keys. "
                    "Ask me questions about **Lumpy Skin Disease**, its clinical symptoms, transmission vectors, "
                    "vaccination schedules, supportive care, or how our **deep learning detection system** works!"
                )
            }
        ]

    # Quick prompt buttons
    st.caption("💡 Quick Question Suggestions:")
    col_q1, col_q2, col_q3, col_q4 = st.columns(4)
    quick_queries = [
        ("❓ What is LSD?", "What is Lumpy Skin Disease?"),
        ("🌡️ Symptoms", "What are the symptoms of Lumpy Skin Disease?"),
        ("🦟 Transmission", "How does Lumpy Skin Disease spread?"),
        ("🛡️ Prevention", "How to prevent and control Lumpy Skin Disease?"),
        ("💉 Vaccination", "What vaccines are available for LSD?"),
        ("🤖 How AI Works", "How does our AI detection system work?"),
        ("💊 Supportive Care", "What is the treatment and supportive care for LSD?"),
        ("📞 Helpline 1962", "What is the emergency helpline number?")
    ]

    selected_quick_query = None
    for idx, (label, query) in enumerate(quick_queries):
        target_col = [col_q1, col_q2, col_q3, col_q4][idx % 4]
        with target_col:
            if st.button(label, key=f"{key_prefix}_btn_{idx}", use_container_width=True):
                selected_quick_query = query

    # If quick question was clicked, handle it
    if selected_quick_query:
        st.session_state[history_key].append({"role": "user", "content": selected_quick_query})
        ans = find_faq_answer(selected_quick_query)
        st.session_state[history_key].append({"role": "assistant", "content": ans})
        st.rerun()

    # Display conversation messages
    chat_box = st.container()
    with chat_box:
        for msg in st.session_state[history_key]:
            avatar = "🐄" if msg["role"] == "assistant" else "🧑‍🌾"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])

    # Chat Input Box
    user_msg = st.chat_input("Ask a question about LSD symptoms, prevention, or AI detection...", key=f"{key_prefix}_input")
    if user_msg:
        st.session_state[history_key].append({"role": "user", "content": user_msg})
        answer = find_faq_answer(user_msg)
        st.session_state[history_key].append({"role": "assistant", "content": answer})
        st.rerun()

    # Reset Conversation Button & Future Improvements
    col_ctrl, col_info = st.columns([1, 4])
    with col_ctrl:
        if st.button("🗑️ Reset Chat", key=f"{key_prefix}_reset_btn", use_container_width=True):
            st.session_state[history_key] = [
                {
                    "role": "assistant",
                    "content": "Conversation history cleared. How can I assist you with Lumpy Skin Disease inquiries?"
                }
            ]
            st.rerun()

    with col_info:
        with st.expander("🚀 Step 6: Future Improvements & Production Roadmap"):
            st.markdown("""
            **Planned Enhancements for Module 2 (LSD Information Assistant):**
            1. **Local Quantized Small Language Model (SLM):** Integrate a 4-bit quantized offline LLM (e.g., Llama-3.2-1B-Instruct or Gemma-2-2B via ONNX Runtime GenAI) for zero-cloud conversational fluency.
            2. **Vector Retrieval-Augmented Generation (Offline RAG):** Embed official WOAH/FAO/ICAR disease control manuals into an offline FAISS / ChromaDB vector index for citation-backed answers.
            3. **Multilingual Speech-to-Text & TTS:** Add offline Whisper and Piper voice synthesis for farmers in regional languages (Kannada, Hindi, Marathi, Telugu).
            4. **Direct Image-to-Chat Triage:** Enable users to drop cattle dermis photos directly into the chat for instant Grad-CAM interpretation and conversational follow-ups.
            5. **Offline Telemetry Sync:** Store farmer queries locally in SQLite and automatically sync with regional veterinary dispensaries when connectivity is restored.
            """)


# ==========================================
# 4. STANDALONE TEST HARNESS
# ==========================================
if __name__ == "__main__":
    st.set_page_config(page_title="LSD Information Assistant", page_icon="💬", layout="wide")
    st.title("🐄 Lumpy Skin Disease Information Assistant (Standalone Test)")
    render_lsd_chatbot(key_prefix="standalone_test")
