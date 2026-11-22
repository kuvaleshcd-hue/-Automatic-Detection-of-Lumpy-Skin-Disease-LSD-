#!/usr/bin/env python3
"""
Herd Transmission Risk Evaluator & Biosecurity Action Planner for Lumpy Skin Disease (LSD)
Implements epidemiological transmission modeling, attack rate projections, and time-phased
biosecurity intervention protocols aligned with FAO, WOAH (OIE), and DAHD India standards.
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# Multilingual Labels & Action Protocols
HERD_STRINGS = {
    "en": {
        "risk_low": "Low Risk (Routine Surveillance)",
        "risk_moderate": "Moderate Risk (Precautionary Alert)",
        "risk_high": "High Risk (Active Containment)",
        "risk_critical": "Critical Risk (Emergency Outbreak)",
        "gauge_title": "Herd Transmission Risk Index (0 - 100)",
        "phase1_title": "Phase 1: Hours 0 – 24 (Emergency Isolation & Vector Barrier)",
        "phase2_title": "Phase 2: Days 1 – 7 (Ring Immunization & Supportive Therapy)",
        "phase3_title": "Phase 3: Days 8 – 28 (Active Herd Surveillance & Milk Safety)",
        "phase4_title": "Phase 4: Days 29 – 60 (Terminal Disinfection & Cordon Lift)",
        "curve_title": "30-Day Epidemiological Projection: Unmitigated vs Mitigated Outbreak",
        "curve_unmitigated": "Unmitigated Outbreak (No Action Plan)",
        "curve_mitigated": "Mitigated (Ring Vaccination & Biosecurity)",
        "curve_xaxis": "Days from Index Case Detection",
        "curve_yaxis": "Cumulative Infected Cattle",
        "metric_risk_score": "Herd Risk Index",
        "metric_attack_rate": "Projected Attack Rate",
        "metric_cases_saved": "Cattle Protected by Plan",
        "metric_milk_loss": "Projected Milk Loss (30d)",
        "metric_econ_loss": "Estimated Economic Impact",
        "metric_cordon": "Mandatory Containment Radius"
    },
    "kn": {
        "risk_low": "ಕಡಿಮೆ ಅಪಾಯ (ನಿಯಮಿತ ಕಣ್ಗಾವಲು)",
        "risk_moderate": "ಮಧ್ಯಮ ಅಪಾಯ (ಮುನ್ನೆಚ್ಚರಿಕೆ ಎಚ್ಚರಿಕೆ)",
        "risk_high": "ಹೆಚ್ಚಿನ ಅಪಾಯ (ಸಕ್ರಿಯ ನಿಯಂತ್ರಣ ವಲಯ)",
        "risk_critical": "ತೀವ್ರ ತುರ್ತು ಅಪಾಯ (ತುರ್ತು ರೋಗ ಹರಡುವಿಕೆ)",
        "gauge_title": "ಮಂದೆ ಹರಡುವಿಕೆಯ ಅಪಾಯದ ಸೂಚ್ಯಂಕ (0 - 100)",
        "phase1_title": "ಹಂತ 1: ಗಂಟೆ 0 - 24 (ತುರ್ತು ಪ್ರತ್ಯೇಕೀಕರಣ & ಕೀಟ ತಡೆಗೋಡೆ)",
        "phase2_title": "ಹಂತ 2: ದಿನ 1 - 7 (ರಿಂಗ್ ಲಸಿಕಾಕರಣ & ಪೋಷಕ ಚಿಕಿತ್ಸೆ)",
        "phase3_title": "ಹಂತ 3: ದಿನ 8 - 28 (ಮಂದೆಯ ದೈನಂದಿನ ಕಣ್ಗಾವಲು & ಹಾಲು ಸುರಕ್ಷತೆ)",
        "phase4_title": "ಹಂತ 4: ದಿನ 29 - 60 (ಕೊಟ್ಟಿಗೆ ಸೋಂಕು ನಿವಾರಣೆ & ಕ್ವಾರಂಟೈನ್ ತೆರವು)",
        "curve_title": "30-ದಿನಗಳ ಸಾಂಕ್ರಾಮಿಕ ಪ್ರಕ್ಷೇಪಣೆ: ನಿಯಂತ್ರಣವಿಲ್ಲದ ವಿರುದ್ಧ AI ನಿಯಂತ್ರಿತ ವಕ್ರರೇಖೆ",
        "curve_unmitigated": "ಯಾವುದೇ ಕ್ರಮವಿಲ್ಲದ ಸೋಂಕು ಹರಡುವಿಕೆ",
        "curve_mitigated": "AI ಲಸಿಕೆ ಮತ್ತು ಜೈವಿಕ ಭದ್ರತಾ ನಿಯಂತ್ರಣ",
        "curve_xaxis": "ರೋಗ ಪತ್ತೆಯಾದ ನಂತರದ ದಿನಗಳು",
        "curve_yaxis": "ಸೋಂಕಿತ ಜಾನುವಾರುಗಳ ಒಟ್ಟು ಸಂಖ್ಯೆ",
        "metric_risk_score": "ಮಂದೆ ಅಪಾಯ ಸೂಚ್ಯಂಕ",
        "metric_attack_rate": "ಅಂದಾಜು ಸೋಂಕು ಹರಡುವ ಪ್ರಮಾಣ",
        "metric_cases_saved": "ಯೋಜನೆಯಿಂದ ರಕ್ಷಿಸಲ್ಪಟ್ಟ ಹಸುಗಳು",
        "metric_milk_loss": "ಅಂದಾಜು ಹಾಲು ಉತ್ಪಾದನೆ ನಷ್ಟ (30 ದಿನ)",
        "metric_econ_loss": "ಒಟ್ಟು ಆರ್ಥಿಕ ನಷ್ಟದ ಅಂದಾಜು",
        "metric_cordon": "ಕಡ್ಡಾಯ ಕ್ವಾರಂಟೈನ್ ನಿಯಂತ್ರಣ ತ್ರಿಜ್ಯ"
    },
    "hi": {
        "risk_low": "कम जोखिम (नियमित निगरानी)",
        "risk_moderate": "मध्यम जोखिम (एहतियाती चेतावनी)",
        "risk_high": "उच्च जोखिम (सक्रिय नियंत्रण क्षेत्र)",
        "risk_critical": "अति-गंभीर जोखिम (आपातकालीन प्रकोप)",
        "gauge_title": "झुंड संचरण जोखिम सूचकांक (0 - 100)",
        "phase1_title": "चरण 1: घंटे 0 - 24 (आपातकालीन अलगाव एवं कीट अवरोध)",
        "phase2_title": "चरण 2: दिन 1 - 7 (रिंग टीकाकरण एवं सहायक चिकित्सा)",
        "phase3_title": "चरण 3: दिन 8 - 28 (दैनिक झुंड निगरानी एवं दुग्ध सुरक्षा)",
        "phase4_title": "चरण 4: दिन 29 - 60 (अंतिम विसंक्रमण एवं क्वारंटाइन समाप्ति)",
        "curve_title": "30-दिवसीय महामारी प्रक्षेपण: अनियंत्रित बनाम AI नियंत्रित प्रकोप",
        "curve_unmitigated": "अनियंत्रित प्रकोप (बिना कार्य योजना)",
        "curve_mitigated": "नियंत्रित (रिंग टीकाकरण एवं जैव-सुरक्षा)",
        "curve_xaxis": "रोग पहचान के बाद के दिन",
        "curve_yaxis": "कुल संक्रमित मवेशी",
        "metric_risk_score": "झुंड जोखिम सूचकांक",
        "metric_attack_rate": "प्रक्षेपित संक्रमण दर",
        "metric_cases_saved": "योजना द्वारा सुरक्षित मवेशी",
        "metric_milk_loss": "दूध उत्पादन में संभावित कमी (30 दिन)",
        "metric_econ_loss": "अनुमानित कुल आर्थिक प्रभाव",
        "metric_cordon": "अनिवार्य नियंत्रण घेरा दायरा"
    }
}

ACTION_STEPS = {
    "phase1": {
        "en": [
            {"id": "p1_1", "text": "Immediate Physical Isolation: Shift the index cow into a separate, dry quarantine pen at least 25 meters downwind from the main herd.", "priority": "CRITICAL"},
            {"id": "p1_2", "text": "Vector Chemical Barrier: Spray barn exterior, slurry drains, and stalls with Synthetic Pyrethroids (Deltamethrin 1% or Cypermethrin) to eradicate Stomoxys biting flies.", "priority": "CRITICAL"},
            {"id": "p1_3", "text": "Statutory Disease Notification: Call National Animal Disease Helpline 1962 or notify the nearest Taluk/District Veterinary Officer.", "priority": "HIGH"},
            {"id": "p1_4", "text": "Movement Freeze: Halt all incoming and outgoing cattle transit, artificial insemination, and shared grazing.", "priority": "HIGH"}
        ],
        "kn": [
            {"id": "p1_1", "text": "ತಕ್ಷಣದ ಭೌತಿಕ ಪ್ರತ್ಯೇಕೀಕರಣ: ಸೋಂಕಿತ ಹಸುವನ್ನು ಮುಖ್ಯ ಮಂದೆಯಿಂದ ಕನಿಷ್ಠ 25 ಮೀಟರ್ ದೂರದಲ್ಲಿರುವ ಪ್ರತ್ಯೇಕ, ಗಾಳಿಯಾಡುವ ಶೆಡ್‌ಗೆ ಸ್ಥಳಾಂತರಿಸಿ.", "priority": "ಅತ್ಯಂತ ತುರ್ತು"},
            {"id": "p1_2", "text": "ಕೀಟನಾಶಕ ತಡೆಗೋಡೆ: ರೋಗ ಹರಡುವ ಕಚ್ಚುವ ನೊಣಗಳು (Stomoxys) ಮತ್ತು ಸೊಳ್ಳೆಗಳನ್ನು ನಾಶಮಾಡಲು ಡೆಲ್ಟಾಮೆಥ್ರಿನ್ ಅಥವಾ ಸೈಪರ್‌ಮೆಥ್ರಿನ್ ಸಿಂಪಡಿಸಿ.", "priority": "ಅತ್ಯಂತ ತುರ್ತು"},
            {"id": "p1_3", "text": "ಅಧಿಕೃತ ರೋಗ ವರದಿ: ರಾಷ್ಟ್ರೀಯ ಪಶು ಸಹಾಯವಾಣಿ 1962 ಗೆ ಕರೆ ಮಾಡಿ ಅಥವಾ ಸ್ಥಳೀಯ ಪಶುವೈದ್ಯಾಧಿಕಾರಿಗೆ ಮಾಹಿತಿ ನೀಡಿ.", "priority": "ಹೆಚ್ಚು"},
            {"id": "p1_4", "text": "ಜಾನುವಾರು ಸಂಚಾರ ನಿಷೇಧ: ಹಸುಗಳ ಖರೀದಿ, ಮಾರಾಟ, ಹಾಲಿನ ವಾಹನಗಳ ಪ್ರವೇಶ ಮತ್ತು ಸಾಮಾನ್ಯ ಮೇಯಿಸುವಿಕೆಯನ್ನು ತಕ್ಷಣ ನಿಲ್ಲಿಸಿ.", "priority": "ಹೆಚ್ಚು"}
        ],
        "hi": [
            {"id": "p1_1", "text": "तत्काल शारीरिक अलगाव: संक्रमित गाय को मुख्य झुंड से कम से कम 25 मीटर दूर एक अलग, हवादार क्वारंटाइन शेड में रखें।", "priority": "अति-गंभीर"},
            {"id": "p1_2", "text": "कीटनाशक अवरोध: खून चूसने वाली मक्खियों और मच्छरों को समाप्त करने के लिए शेड और नालियों में डेल्टामेथ्रिन 1% या साइपरमेथ्रिन का छिड़काव करें।", "priority": "अति-गंभीर"},
            {"id": "p1_3", "text": "आधिकारिक रोग सूचना: राष्ट्रीय पशु हेल्पलाइन 1962 पर कॉल करें या नजदीकी पशु चिकित्सालय को तत्काल सूचित करें।", "priority": "उच्च"},
            {"id": "p1_4", "text": "मवेशी आवागमन पर रोक: सभी मवेशियों के आने-जाने, बिक्री, कृत्रिम गर्भाधान और सामूहिक चराई पर तुरंत रोक लगाएं।", "priority": "उच्च"}
        ]
    },
    "phase2": {
        "en": [
            {"id": "p2_1", "text": "Ring Vaccination Blitz: Inoculate all healthy, non-febrile cattle within a 3–5 km radius using homologous Goatpox / LSD vaccine (3 ml s/c).", "priority": "CRITICAL"},
            {"id": "p2_2", "text": "Systemic Antipyretic Therapy: Administer Meloxicam (0.5 mg/kg) or Flunixin meglumine to relieve acute pyrexia (>40°C) and dermis pain.", "priority": "HIGH"},
            {"id": "p2_3", "text": "Topical Antisepsis & Larvicide: Apply Povidone-Iodine 5% or herbal spray on cutaneous nodules to prevent maggot infestation (myiasis).", "priority": "HIGH"},
            {"id": "p2_4", "text": "Nutritional & Hydration Support: Provide palatable soft green fodder, liver tonic, vitamin E + selenium, and oral rehydration electrolytes.", "priority": "MEDIUM"}
        ],
        "kn": [
            {"id": "p2_1", "text": "ರಿಂಗ್ ಲಸಿಕಾಕರಣ ಅಭಿಯಾನ: ಸೋಂಕಿನ ಕೇಂದ್ರದಿಂದ 3-5 ಕಿ.ಮೀ ವ್ಯಾಪ್ತಿಯಲ್ಲಿರುವ ಎಲ್ಲಾ ಆರೋಗ್ಯವಂತ ಹಸುಗಳಿಗೆ ಹೋಮೋಲೋಗಸ್ ಗೋಟ್‌ಪಾಕ್ಸ್ ಲಸಿಕೆ ಹಾಕಿಸಿ.", "priority": "ಅತ್ಯಂತ ತುರ್ತು"},
            {"id": "p2_2", "text": "ಜ್ವರ ಮತ್ತು ನೋವು ನಿವಾರಣೆ: ಅಧಿಕ ಜ್ವರವನ್ನು (>40°C) ನಿಯಂತ್ರಿಸಲು ಪಶುವೈದ್ಯರ ಸಲಹೆಯಂತೆ ಮೆಲೋಕ್ಸಿಕಾಮ್ ಅಥವಾ ಫ್ಲುನಿಕ್ಸಿನ್ ಔಷಧ ನೀಡಿ.", "priority": "ಹೆಚ್ಚು"},
            {"id": "p2_3", "text": "ಗಾಯಗಳಿಗೆ ನಂಜುನಿರೋಧಕ: ಚರ್ಮದ ಗಂಟುಗಳು ಹುಣ್ಣಾಗಿ ಹುಳು ಬೀಳದಂತೆ (ಮೈಯಾಸಿಸ್) ಪೊವಿಡೋನ್ ಅಯೋಡಿನ್ ಅಥವಾ ಬೇವಿನ ಎಣ್ಣೆ ಸಿಂಪಡಿಸಿ.", "priority": "ಹೆಚ್ಚು"},
            {"id": "p2_4", "text": "ಪೌಷ್ಟಿಕ ಆಹಾರ ಮತ್ತು ಜಲಸಂಚಯನ: ಮೃದುವಾದ ಹಸಿರು ಮೇವು, ಯಕೃತ್ತಿನ ಟಾನಿಕ್ ಮತ್ತು ಎಲೆಕ್ಟ್ರೋಲೈಟ್ ನೀರನ್ನು ನೀಡಿ.", "priority": "ಮಧ್ಯಮ"}
        ],
        "hi": [
            {"id": "p2_1", "text": "रिंग टीकाकरण अभियान: प्रकोप केंद्र से 3-5 किमी के दायरे में सभी स्वस्थ गायों को गोटपॉक्स/नीथलिन लंपी वैक्सीन लगवाएं।", "priority": "अति-गंभीर"},
            {"id": "p2_2", "text": "बुखार और दर्द निवारण: तेज बुखार (>40°C) कम करने के लिए मेलोक्सिकैम (0.5 mg/kg) या फ्लुनिक्सिन का उपयोग करें।", "priority": "उच्च"},
            {"id": "p2_3", "text": "घावों पर एंटीसेप्टिक लेप: त्वचा की गांठों पर पोवीडोन आयोडीन 5% या हर्बल स्प्रे लगाएं ताकि कीड़े (मैगट्स) न पड़ें।", "priority": "उच्च"},
            {"id": "p2_4", "text": "पोषण और ऊर्जा सहयोग: सुपाच्य हरा चारा, लिवर टॉनिक, विटामिन ई और इलेक्ट्रोलाइट का घोल दें।", "priority": "मध्यम"}
        ]
    },
    "phase3": {
        "en": [
            {"id": "p3_1", "text": "Twice-Daily Rectal Temperature Triage: Check all contact herd cattle at 07:00 and 17:00; temperature >39.5°C signals early viremia.", "priority": "HIGH"},
            {"id": "p3_2", "text": "Strict Milk Safety & Withdrawal: Pasteurize or boil all milk thoroughly; adhere strictly to antibiotic withholding period (7–14 days).", "priority": "HIGH"},
            {"id": "p3_3", "text": "Daily Premise Chemical Disinfection: Disinfect watering troughs and stalls daily using 2–3% Sodium Hypochlorite or 1% Virkon-S.", "priority": "MEDIUM"},
            {"id": "p3_4", "text": "Stagnant Water Drainage: Eliminate standing mud pools and waterlogged manure heaps within 200m of the shed.", "priority": "MEDIUM"}
        ],
        "kn": [
            {"id": "p3_1", "text": "ದಿನಕ್ಕೆ ಎರಡು ಬಾರಿ ತಾಪಮಾನ ತಪಾಸಣೆ: ಮಂದೆಯ ಉಳಿದ ಹಸುಗಳ ತಾಪಮಾನವನ್ನು ಬೆಳಗ್ಗೆ ಮತ್ತು ಸಂಜೆ ಪರಿಶೀಲಿಸಿ (39.5°C ಕ್ಕಿಂತ ಹೆಚ್ಚು ಜ್ವರವಿದ್ದರೆ ಮುನ್ಸೂಚನೆ).", "priority": "ಹೆಚ್ಚು"},
            {"id": "p3_2", "text": "ಹಾಲು ಸುರಕ್ಷತೆ: ಹಾಲನ್ನು ಕಡ್ಡಾಯವಾಗಿ ಚೆನ್ನಾಗಿ ಕುದಿಸಿ ಅಥವಾ ಪಾಶ್ಚರೀಕರಿಸಿ; ಆಂಟಿಬಯೋಟಿಕ್ ನೀಡಿದ್ದರೆ 7-14 ದಿನ ಹಾಲನ್ನು ಮಾರಾಟ ಮಾಡಬೇಡಿ.", "priority": "ಹೆಚ್ಚು"},
            {"id": "p3_3", "text": "ದೈನಂದಿನ ಕೊಟ್ಟಿಗೆ ನೈರ್ಮಲ್ಯ: ಕುಡಿಯುವ ನೀರಿನ ತೊಟ್ಟಿ ಮತ್ತು ನೆಲವನ್ನು ಶೇ. 2-3 ಸೋಡಿಯಂ ಹೈಪೋಕ್ಲೋರೈಟ್ ದ್ರಾವಣದಿಂದ ತೊಳೆಯಿರಿ.", "priority": "ಮಧ್ಯಮ"},
            {"id": "p3_4", "text": "ನಿಂತ ನೀರು ತೆರವು: ಕೊಟ್ಟಿಗೆಯ ಸುತ್ತ ಸೊಳ್ಳೆ ಮತ್ತು ನೊಣಗಳು ಮೊಟ್ಟೆಯಿಡಲು ಕಾರಣವಾಗುವ ನಿಂತ ನೀರು ಮತ್ತು ಗೊಬ್ಬರದ ಗುಂಡಿಗಳನ್ನು ಮುಚ್ಚಿ.", "priority": "ಮಧ್ಯಮ"}
        ],
        "hi": [
            {"id": "p3_1", "text": "दैनिक तापमान निगरानी: संपर्क में आए अन्य पशुओं का तापमान सुबह-शाम मापें (39.5°C से अधिक बुखार प्रारंभिक संक्रमण का संकेत है)।", "priority": "उच्च"},
            {"id": "p3_2", "text": "दूध सुरक्षा एवं विथड्रॉल: दूध को हमेशा अच्छी तरह उबालकर या पाश्चुरीकृत करके ही उपयोग करें; दवा की अवधि में दूध न बेचें।", "priority": "उच्च"},
            {"id": "p3_3", "text": "दैनिक शेड विसंक्रमण: पानी की टंकियों और फर्श को 2-3% सोडियम हाइपोक्लोराइट घोल से रोजाना साफ करें।", "priority": "मध्यम"},
            {"id": "p3_4", "text": "ठहरे हुए पानी की निकासी: शेड के 200 मीटर के दायरे में कीचड़ और रुके हुए गंदे पानी को तुरंत साफ करें।", "priority": "मध्यम"}
        ]
    },
    "phase4": {
        "en": [
            {"id": "p4_1", "text": "Necrotic Scab Clearance Inspection: Verify complete sloughing of necrotic plugs ('sitfasts') and intact epithelialization before release.", "priority": "HIGH"},
            {"id": "p4_2", "text": "Terminal Barn Caustic Fumigation: Wash empty isolation pens with 2% Sodium Hydroxide (caustic soda) or formalin solution.", "priority": "HIGH"},
            {"id": "p4_3", "text": "Gradual Re-Integration & Quarantine Lifting: Lift quarantine only after 28–42 days of zero new clinical eruptions in the herd.", "priority": "MEDIUM"},
            {"id": "p4_4", "text": "Economic Compensation Registration: Submit certified veterinary diagnostic reports to claim state livestock insurance / relief funds.", "priority": "MEDIUM"}
        ],
        "kn": [
            {"id": "p4_1", "text": "ಗಾಯಗಳ ಪರಿಶೀಲನೆ: ಚರ್ಮದ ನೆಕ್ರೋಟಿಕ್ ಗಾಯಗಳು ಸಂಪೂರ್ಣವಾಗಿ ಒಣಗಿ ಹೊಸ ಚರ್ಮ ಬಂದಿದೆಯೇ ಎಂದು ಪರೀಕ್ಷಿಸಿ.", "priority": "ಹೆಚ್ಚು"},
            {"id": "p4_2", "text": "ಅಂತಿಮ ಕೊಟ್ಟಿಗೆ ಸೋಂಕು ನಿವಾರಣೆ: ಖಾಲಿ ಪ್ರತ್ಯೇಕೀಕರಣ ಕೊಠಡಿಯನ್ನು 2% ಕಾಸ್ಟಿಕ್ ಸೋಡಾ ಅಥವಾ ಫಾರ್ಮಾಲಿನ್ ದ್ರಾವಣದಿಂದ ತೊಳೆಯಿರಿ.", "priority": "ಹೆಚ್ಚು"},
            {"id": "p4_3", "text": "ಮಂದೆಗೆ ಮರುಸೇರ್ಪಡೆ: ಮಂದೆಯಲ್ಲಿ ಕನಿಷ್ಠ 28-42 ದಿನಗಳವರೆಗೆ ಯಾವುದೇ ಹೊಸ ಪ್ರಕರಣಗಳು ಬಾರದಿದ್ದಲ್ಲಿ ಮಾತ್ರ ಕ್ವಾರಂಟೈನ್ ತೆರವುಗೊಳಿಸಿ.", "priority": "ಮಧ್ಯಮ"},
            {"id": "p4_4", "text": "ಪರಿಹಾರ ನೋಂದಣಿ: ಸರ್ಕಾರದ ಪಶು ವಿಮೆ ಮತ್ತು ನಷ್ಟ ಪರಿಹಾರ ಪಡೆಯಲು ಅಧಿಕೃತ PDF ವೈದ್ಯಕೀಯ ವರದಿಯನ್ನು ಸಲ್ಲಿಸಿ.", "priority": "ಮಧ್ಯಮ"}
        ],
        "hi": [
            {"id": "p4_1", "text": "घाव सुखाने की पुष्टि: यह सुनिश्चित करें कि सभी सूखी पपड़ी गिर चुकी है और नई स्वस्थ त्वचा आ गई है।", "priority": "उच्च"},
            {"id": "p4_2", "text": "अंतिम शेड विसंक्रमण: आइसोलेशन बाड़े को खाली करके 2% कॉस्टिक सोडा या फॉर्मेलिन घोल से धोएं।", "priority": "उच्च"},
            {"id": "p4_3", "text": "पुनः एकीकरण एवं प्रतिबंध हटाना: पूरे झुंड में 28-42 दिनों तक कोई नया केस न आने के बाद ही क्वारंटाइन समाप्त करें।", "priority": "मध्यम"},
            {"id": "p4_4", "text": "मुआवजा दावा पंजीकरण: सरकारी पशु राहत योजना या बीमा दावे हेतु प्रमाणित पशु चिकित्सा PDF रिपोर्ट जमा करें।", "priority": "मध्यम"}
        ]
    }
}

def compute_herd_risk(
    is_lsd: bool,
    severity_info: dict = None,
    herd_size: int = 25,
    vaccinated_pct: float = 20.0,
    vector_pressure: str = "high",
    outbreak_proximity: str = "near",
    housing_density: str = "semi_intensive",
    milking_cows: int = 15,
    daily_yield_per_cow: float = 12.0
) -> dict:
    """
    Computes objective herd transmission risk index (0 - 100), 30-day projected
    attack rates (unmitigated vs intervened), and economic loss forecasting.
    """
    # 1. Index Case Baseline (35 pts max)
    if not is_lsd:
        base_pts = 6.0  # Background threat in endemic belt
    else:
        sev_grade = severity_info.get("grade_num", 2) if severity_info else 2
        if sev_grade == 1:
            base_pts = 22.0
        elif sev_grade == 2:
            base_pts = 28.0
        else:
            base_pts = 35.0

    # 2. Vaccination Gap Shield Deficit (25 pts max)
    vax_clean = max(0.0, min(100.0, float(vaccinated_pct)))
    vax_gap_pts = (100.0 - vax_clean) * 0.25

    # 3. Vector Pressure (15 pts max)
    vector_map = {"low": 3.0, "moderate": 8.5, "high": 15.0}
    vector_pts = vector_map.get(vector_pressure.lower(), 12.0)

    # 4. Outbreak Proximity / Spatial Ring (15 pts max)
    prox_map = {"immediate": 15.0, "near": 11.0, "moderate": 6.0, "distant": 1.5}
    prox_pts = prox_map.get(outbreak_proximity.lower(), 10.0)

    # 5. Housing & Herd Density (10 pts max)
    house_map = {"loose_crowded": 10.0, "semi_intensive": 6.0, "isolated_screened": 1.5}
    house_pts = house_map.get(housing_density.lower(), 6.0)

    # Composite Herd Risk Score (0 - 100)
    risk_score = int(round(np.clip(base_pts + vax_gap_pts + vector_pts + prox_pts + house_pts, 5.0, 98.0)))

    # Risk Tier & Palette
    if risk_score < 25:
        tier_key = "risk_low"
        risk_color = "#10B981"  # Emerald
        tier_code = "LOW"
        unmit_attack_rate = 8.5
        mit_attack_rate = 1.5
        containment_radius_km = 1.0
        quarantine_days = 14
        r0_est = 0.95
    elif risk_score < 50:
        tier_key = "risk_moderate"
        risk_color = "#F59E0B"  # Amber
        tier_code = "MODERATE"
        unmit_attack_rate = 22.0
        mit_attack_rate = 4.0
        containment_radius_km = 3.0
        quarantine_days = 21
        r0_est = 1.85
    elif risk_score < 75:
        tier_key = "risk_high"
        risk_color = "#F97316"  # Orange
        tier_code = "HIGH"
        unmit_attack_rate = 42.0
        mit_attack_rate = 7.5
        containment_radius_km = 5.0
        quarantine_days = 28
        r0_est = 2.85
    else:
        tier_key = "risk_critical"
        risk_color = "#EF4444"  # Red
        tier_code = "CRITICAL"
        unmit_attack_rate = 65.0
        mit_attack_rate = 12.0
        containment_radius_km = 10.0
        quarantine_days = 42
        r0_est = 3.95

    # Case Counts
    h_size = max(1, herd_size)
    projected_unmit_cases = int(round(h_size * (unmit_attack_rate / 100.0)))
    if is_lsd and projected_unmit_cases < 1:
        projected_unmit_cases = 1
    projected_mit_cases = int(round(h_size * (mit_attack_rate / 100.0)))
    if is_lsd and projected_mit_cases < 1:
        projected_mit_cases = 1
    cases_saved = max(0, projected_unmit_cases - projected_mit_cases)

    # Economic & Milk Loss Projections (30 Days)
    m_cows = min(h_size, max(0, milking_cows))
    lactating_ratio = m_cows / float(h_size) if h_size > 0 else 0.5
    infected_lactating_unmit = projected_unmit_cases * lactating_ratio

    # Infected cows drop ~55% milk yield over a 21-day acute period
    daily_lost_liters = infected_lactating_unmit * (daily_yield_per_cow * 0.55)
    total_lost_liters = int(round(daily_lost_liters * 24.0))

    # Economic impact: Milk loss @ ₹38/L + ₹2,400 per infected head supportive therapy/vet charges
    milk_loss_inr = total_lost_liters * 38.0
    medical_cost_inr = projected_unmit_cases * 2400.0
    total_economic_impact_inr = int(round(milk_loss_inr + medical_cost_inr))

    # Cost saved by implementing AI Action Plan
    econ_saved_inr = int(round(total_economic_impact_inr * (cases_saved / max(1, projected_unmit_cases))))

    return {
        "risk_score": risk_score,
        "tier_key": tier_key,
        "tier_code": tier_code,
        "risk_color": risk_color,
        "r0_estimate": r0_est,
        "herd_size": h_size,
        "vaccinated_pct": vax_clean,
        "unmitigated_attack_rate": unmit_attack_rate,
        "mitigated_attack_rate": mit_attack_rate,
        "projected_unmit_cases": projected_unmit_cases,
        "projected_mit_cases": projected_mit_cases,
        "cases_saved": cases_saved,
        "containment_radius_km": containment_radius_km,
        "quarantine_days": quarantine_days,
        "total_lost_liters": total_lost_liters,
        "total_economic_impact_inr": total_economic_impact_inr,
        "econ_saved_inr": econ_saved_inr
    }

def create_herd_risk_gauge(risk_score: int, risk_color: str, lang: str = "en") -> go.Figure:
    """
    Renders an interactive radial gauge / speedometer chart for the Herd Risk Index.
    """
    t = HERD_STRINGS.get(lang, HERD_STRINGS["en"])
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"<b>{t['gauge_title']}</b>", 'font': {'size': 14, 'color': '#0F172A'}},
        number={'suffix': "/100", 'font': {'size': 28, 'color': risk_color, 'family': 'Arial'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1.5, 'tickcolor': "#475569"},
            'bar': {'color': risk_color, 'thickness': 0.28},
            'bgcolor': "white",
            'borderwidth': 1.5,
            'bordercolor': "#CBD5E1",
            'steps': [
                {'range': [0, 25], 'color': '#DCFCE7'},
                {'range': [25, 50], 'color': '#FEF3C7'},
                {'range': [50, 75], 'color': '#FFEDD5'},
                {'range': [75, 100], 'color': '#FEE2E2'}
            ],
            'threshold': {
                'line': {'color': '#991B1B', 'width': 3.5},
                'thickness': 0.75,
                'value': risk_score
            }
        }
    ))
    fig.update_layout(
        height=220,
        margin=dict(l=25, r=25, t=35, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        font={'color': "#1E293B"}
    )
    return fig

def create_transmission_projection_chart(risk_data: dict, lang: str = "en") -> go.Figure:
    """
    Generates a 30-day epidemiological projection curve comparing
    unmitigated transmission vs. mitigated curve under the AI Action Plan.
    """
    t = HERD_STRINGS.get(lang, HERD_STRINGS["en"])
    days = np.arange(0, 31)

    # Sigmoidal epidemiological trajectory
    unmit_total = float(risk_data["projected_unmit_cases"])
    mit_total = float(risk_data["projected_mit_cases"])
    k_unmit = 0.22
    k_mit = 0.14
    mid_point = 12.0

    curve_unmit = [round(unmit_total / (1.0 + np.exp(-k_unmit * (d - mid_point))), 1) for d in days]
    curve_mit = [round(mit_total / (1.0 + np.exp(-k_mit * (d - 7.0))), 1) for d in days]

    # Ensure Day 0 is baseline
    curve_unmit[0] = 1.0 if unmit_total >= 1 else 0.0
    curve_mit[0] = 1.0 if mit_total >= 1 else 0.0

    fig = go.Figure()

    # Unmitigated Trajectory
    fig.add_trace(go.Scatter(
        x=days,
        y=curve_unmit,
        mode='lines+markers',
        name=t["curve_unmitigated"],
        line=dict(color='#EF4444', width=3.5),
        marker=dict(size=4),
        fill='tozeroy',
        fillcolor='rgba(239, 68, 68, 0.12)'
    ))

    # Mitigated Trajectory
    fig.add_trace(go.Scatter(
        x=days,
        y=curve_mit,
        mode='lines+markers',
        name=t["curve_mitigated"],
        line=dict(color='#10B981', width=3.5),
        marker=dict(size=4),
        fill='tozeroy',
        fillcolor='rgba(16, 185, 129, 0.20)'
    ))

    fig.update_layout(
        title=f"<b>{t['curve_title']}</b>",
        title_font=dict(size=13, color='#0F172A'),
        xaxis=dict(title=t["curve_xaxis"], gridcolor='#E2E8F0', zeroline=False),
        yaxis=dict(title=t["curve_yaxis"], gridcolor='#E2E8F0', zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=260,
        margin=dict(l=25, r=20, t=45, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F8FAFC"
    )
    return fig
