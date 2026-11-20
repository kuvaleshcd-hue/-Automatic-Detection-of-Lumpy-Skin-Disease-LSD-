#!/usr/bin/env python3
"""
Clinical Severity Grading Engine for Bovine Lumpy Skin Disease (LSD)
Builds directly on Grad-CAM Class Activation Heatmaps & CNN diagnostic telemetry to quantify:
  1. Lesion Dermis Surface Area Coverage (%)
  2. Severe Necrotic Core Density (%)
  3. Composite Clinical Severity Score (0 to 100)
  4. Clinical Staging: Grade 0 (Negative), Grade 1 (Mild), Grade 2 (Moderate), Grade 3 (Severe)
  5. Stage-specific veterinary clinical intervention & biosecurity protocols.
Aligned with FAO / WOAH (World Organisation for Animal Health) veterinary guidelines.
"""

import numpy as np

def compute_severity_from_heatmap(heatmap, is_lsd=True, lsd_confidence=98.5):
    """
    Computes objective clinical severity score and staging from Grad-CAM activation heatmap.
    
    Parameters:
        heatmap (np.ndarray): 2D normalized activation matrix [0, 1] from Grad-CAM.
        is_lsd (bool): Binary diagnosis result.
        lsd_confidence (float): Model confidence score (0-100%).
        
    Returns:
        dict: Full clinical severity grading metrics, prognosis, and tailored action plan.
    """
    if heatmap is None or not is_lsd:
        return {
            "score": 0,
            "grade_num": 0,
            "grade_label_en": "Grade 0: Normal / Negative (No Lesions)",
            "grade_label_kn": "ಗ್ರೇಡ್ 0: ಸಾಮಾನ್ಯ / ನಕಾರಾತ್ಮಕ (ಯಾವುದೇ ಗಾಯಗಳಿಲ್ಲ)",
            "grade_label_hi": "ग्रेड 0: सामान्य / स्वस्थ (कोई घाव नहीं)",
            "stage_en": "Normal Healthy Dermis",
            "stage_kn": "ಆರೋಗ್ಯಕರ ಚರ್ಮ",
            "stage_hi": "स्वस्थ सामान्य त्वचा",
            "badge_color": "#10B981",
            "badge_bg": "#DCFCE7",
            "badge_text": "NORMAL / NEGATIVE",
            "coverage_pct": 0.0,
            "necrotic_pct": 0.0,
            "prognosis_en": "Healthy (100% Normal Vitality)",
            "prognosis_kn": "ಸಂಪೂರ್ಣ ಆರೋಗ್ಯಕರ (100% ಚೇತರಿಕೆ)",
            "prognosis_hi": "पूर्णतः स्वस्थ (100% सामान्य स्थिति)",
            "quarantine_days": 0,
            "clinical_summary_en": "No cutaneous circumscribed nodules or inflammatory poxvirus activations detected on cattle dermis.",
            "clinical_summary_kn": "ಚರ್ಮದ ಮೇಲೆ ಯಾವುದೇ ಗಂಟುಗಳು ಅಥವಾ ವೈರಸ್ ಲಕ್ಷಣಗಳು ಕಂಡುಬಂದಿಲ್ಲ.",
            "clinical_summary_hi": "मवेशी की त्वचा पर कोई गांठ या पॉक्सवायरस सूजन नहीं पाई गई।",
            "treatment_steps_en": [
                "Continue standard daily dairy herd inspection and hygiene maintenance.",
                "Administer annual preventative homologous Goat Pox / LSD vaccine before insect breeding season.",
                "Maintain periodic fly and tick control around barns using pyrethroid sprays."
            ],
            "treatment_steps_kn": [
                "ದೈನಂದಿನ ಹೈನುಗಾರಿಕೆ ಸ್ವಚ್ಛತೆ ಮತ್ತು ಜಾನುವಾರು ತಪಾಸಣೆ ಮುಂದುವರಿಸಿ.",
                "ನೊಣಗಳ ಸಂತಾನೋತ್ಪತ್ತಿ ಕಾಲಕ್ಕೆ ಮುನ್ನ ವಾರ್ಷಿಕ ರೋಗನಿರೋಧಕ ಲಸಿಕೆ ನೀಡಿ.",
                "ಕೊಟ್ಟಿಗೆಯ ಸುತ್ತ ನೊಣ ಮತ್ತು ಉಣ್ಣೆ ನಿಯಂತ್ರಣ ಕ್ರಮಗಳನ್ನು ಪಾಲಿಸಿ."
            ],
            "treatment_steps_hi": [
                "दैनिक डेयरी स्वच्छता और पशु स्वास्थ्य निगरानी जारी रखें।",
                "मक्खी और मच्छर प्रजनन मौसम से पहले वार्षिक गोट पॉक्स / लंपी टीका लगवाएं।",
                "बाड़े के आसपास कीटनाशक छिड़काव कर मक्खी और चिचड़ी नियंत्रण रखें।"
            ]
        }

    # Ensure heatmap is a 2D numpy float array normalized [0, 1]
    h_arr = np.array(heatmap, dtype=np.float32)
    if np.max(h_arr) > 1.0:
        h_arr = h_arr / 255.0
    if np.max(h_arr) > 0:
        h_arr = h_arr / np.max(h_arr)

    # 1. Metric: Active Lesion Coverage (% of dermis area with significant attention > 0.38)
    lesion_mask = h_arr >= 0.38
    coverage_pct = round(float(np.mean(lesion_mask) * 100.0), 2)

    # 2. Metric: Severe Necrotic Core Density (% of dermis area with peak attention > 0.72)
    necrotic_mask = h_arr >= 0.72
    necrotic_pct = round(float(np.mean(necrotic_mask) * 100.0), 2)

    # 3. Composite Severity Score (0 - 100 scale)
    # Weighted formula: 48% Lesion Coverage + 32% Necrotic Density + 20% Model Confidence
    comp_cov = min(100.0, coverage_pct * 2.85)
    comp_nec = min(100.0, necrotic_pct * 4.60)
    comp_conf = float(lsd_confidence)
    raw_score = (0.48 * comp_cov) + (0.32 * comp_nec) + (0.20 * comp_conf)
    severity_score = int(np.clip(np.round(raw_score), 10, 98))

    # 4. Clinical Grading Assignment (Aligned with FAO / WOAH LSD Field Manual)
    if severity_score <= 38:
        # Grade 1: Mild
        return {
            "score": severity_score,
            "grade_num": 1,
            "grade_label_en": "Grade 1: Mild (Stage 1 - Early Localized Infection)",
            "grade_label_kn": "ಗ್ರೇಡ್ 1: ಸೌಮ್ಯ (ಹಂತ 1 - ಆರಂಭಿಕ ಸ್ಥಳೀಯ ಸೋಂಕು)",
            "grade_label_hi": "ग्रेड 1: हल्का (स्टेज 1 - प्रारंभिक स्थानीय संक्रमण)",
            "stage_en": "Mild / Localized Lesions",
            "stage_kn": "ಸೌಮ್ಯ / ಸೀಮಿತ ಗಂಟುಗಳು",
            "stage_hi": "हल्की / सीमित गांठें",
            "badge_color": "#D97706",
            "badge_bg": "#FEF3C7",
            "badge_text": "GRADE 1: MILD INFECTION",
            "coverage_pct": coverage_pct,
            "necrotic_pct": necrotic_pct,
            "prognosis_en": "Favorable (85–95% Complete Recovery)",
            "prognosis_kn": "ಉತ್ತಮ (ಶೇ. 85-95 ಗುಣಮುಖ ಸಂಭವನೀಯತೆ)",
            "prognosis_hi": "अनुकूल (85-95% पूर्ण स्वस्थ होने की संभावना)",
            "quarantine_days": 21,
            "clinical_summary_en": f"Early localized cutaneous nodules identified ({coverage_pct}% dermis involvement). Lesions are circumscribed and non-ulcerated with low systemic organ distress.",
            "clinical_summary_kn": f"ಆರಂಭಿಕ ಸೀಮಿತ ಚರ್ಮ ಗಂಟುಗಳು ಪತ್ತೆಯಾಗಿವೆ (ಶೇ. {coverage_pct} ಭಾಗ). ಗಾಯಗಳು ಆಳವಾಗಿಲ್ಲ ಮತ್ತು ಚಿಕಿತ್ಸೆಯಿಂದ ಬೇಗ ಗುಣಮುಖವಾಗಬಹುದು.",
            "clinical_summary_hi": f"प्रारंभिक स्थानीय त्वचा गांठें पाई गईं ({coverage_pct}% त्वचा प्रभावित)। घाव गहरे नहीं हैं और समय पर देखभाल से तेजी से ठीक हो सकते हैं।",
            "treatment_steps_en": [
                "Strict pen isolation for 21 days in a vector-screened enclosure.",
                "Apply topical Povidone-iodine (5%) or fly-repellent antiseptic ointment twice daily to prevent fly strike.",
                "Administer oral/injectable NSAID (Meloxicam 0.5 mg/kg) once daily for 3 days to relieve fever and pain.",
                "Ensure clean drinking water with oral electrolytes and fresh green fodder."
            ],
            "treatment_steps_kn": [
                "ಸೋಂಕಿತ ಹಸುವನ್ನು 21 ದಿನಗಳ ಕಾಲ ಪ್ರತ್ಯೇಕ ಕೊಟ್ಟಿಗೆಯಲ್ಲಿ ಕ್ವಾರಂಟೈನ್ ಮಾಡಿ.",
                "ಗಂಟುಗಳ ಮೇಲೆ ದಿನಕ್ಕೆ ಎರಡು ಬಾರಿ ಪೊವಿಡೋನ್ ಅಯೋಡಿನ್ (5%) ಅಥವಾ ಬೇವಿನ ಮುಲಾಮು ಹಚ್ಚಿ ನೊಣ ಕೂರದಂತೆ ತಡೆಯಿರಿ.",
                "ಜ್ವರ ಮತ್ತು ನೋವು ನಿವಾರಣೆಗೆ ಪಶುವೈದ್ಯರ ಸಲಹೆಯಂತೆ ಮೆಲೋಕ್ಸಿಕಾಮ್ ನೀಡಿ.",
                "ಸ್ವಚ್ಛ ಕುಡಿಯುವ ನೀರು, ಎಲೆಕ್ಟ್ರೋಲೈಟ್ಸ್ ಮತ್ತು ತಾಜಾ ಮೇವು ಒದಗಿಸಿ."
            ],
            "treatment_steps_hi": [
                "संक्रमित पशु को 21 दिनों के लिए अलग बाड़े में क्वारंटाइन करें।",
                "गांठों पर दिन में दो बार पोवीडोन आयोडीन (5%) या नीम का तेल लगाएं ताकि मक्खियां न बैठें।",
                "बुखार और दर्द निवारण हेतु पशु चिकित्सक के परामर्श से मेलोक्सिकैम दें।",
                "स्वच्छ पानी, इलेक्ट्रोलाइट्स और पौष्टिक हरा चारा उपलब्ध कराएं।"
            ]
        }
    elif severity_score <= 68:
        # Grade 2: Moderate
        return {
            "score": severity_score,
            "grade_num": 2,
            "grade_label_en": "Grade 2: Moderate (Stage 2 - Multifocal Systemic Spread)",
            "grade_label_kn": "ಗ್ರೇಡ್ 2: ಮಧ್ಯಮ (ಹಂತ 2 - ಬಹು-ವಲಯ ಹರಡುವಿಕೆ)",
            "grade_label_hi": "ग्रेड 2: मध्यम (स्टेज 2 - बहु-क्षेत्रीय फैलाव)",
            "stage_en": "Moderate / Multifocal Eruptions",
            "stage_kn": "ಮಧ್ಯಮ / ಬಹು-ವಲಯ ಗಾಯಗಳು",
            "stage_hi": "मध्यम / व्यापक गांठें",
            "badge_color": "#EA580C",
            "badge_bg": "#FFEDD5",
            "badge_text": "GRADE 2: MODERATE INFECTION",
            "coverage_pct": coverage_pct,
            "necrotic_pct": necrotic_pct,
            "prognosis_en": "Guarded to Fair (65–80% Recovery with Medical Support)",
            "prognosis_kn": "ಎಚ್ಚರಿಕೆ ಅಗತ್ಯ (ಶೇ. 65-80 ಚೇತರಿಕೆ ಸಾಧ್ಯತೆ)",
            "prognosis_hi": "सतर्कता आवश्यक (65-80% स्वस्थ होने की संभावना)",
            "quarantine_days": 28,
            "clinical_summary_en": f"Multifocal eruptive nodules covering {coverage_pct}% of inspected dermis with {necrotic_pct}% necrotic core density. High risk of secondary bacterial cellulitis and prescapular lymphadenopathy.",
            "clinical_summary_kn": f"ದೇಹದ ಶೇ. {coverage_pct} ಭಾಗದಲ್ಲಿ ಗಂಟುಗಳು ಹರಡಿದ್ದು, ಶೇ. {necrotic_pct} ರಷ್ಟು ಗಾಯಗಳಲ್ಲಿ ತೀವ್ರತೆ ಕಾಣಿಸಿಕೊಂಡಿದೆ. ದ್ವಿತೀಯ ಬ್ಯಾಕ್ಟೀರಿಯಾ ಸೋಂಕು ತಡೆಗೆ ತುರ್ತು ಆಂಟಿಬಯೋಟಿಕ್ ಅಗತ್ಯ.",
            "clinical_summary_hi": f"शरीर के {coverage_pct}% हिस्से में गांठें फैल चुकी हैं तथा {necrotic_pct}% गंभीर घाव हैं। द्वितीयक बैक्टीरियल संक्रमण रोकने के लिए तुरंत एंटीबायोटिक जरूरी है।",
            "treatment_steps_en": [
                "Strict herd isolation for 28 days with perimeter disinfection using 2% sodium hypochlorite.",
                "Administer broad-spectrum antimicrobial (Long-Acting Oxytetracycline 20 mg/kg IM) to prevent secondary bronchopneumonia.",
                "Administer NSAID antipyretic (Meloxicam 0.5 mg/kg or Flunixin meglumine) for 5 consecutive days.",
                "Wash open ulcerations with mild potassium permanganate (1:1000) solution followed by antiseptic spray.",
                "Initiate immediate ring vaccination of all healthy herd members within a 5 km zone."
            ],
            "treatment_steps_kn": [
                "ಕನಿಷ್ಠ 28 ದಿನಗಳ ಕಾಲ ಕಟ್ಟುನಿಟ್ಟಾದ ಕ್ವಾರಂಟೈನ್ ಮತ್ತು ಕೊಟ್ಟಿಗೆ ಸೋಂಕು ನಿವಾರಣೆ.",
                "ನ್ಯುಮೋನಿಯಾ ಮತ್ತು ಸೋಂಕು ತಡೆಯಲು ಲಾಂಗ್ ಆಕ್ಟಿಂಗ್ ಆಕ್ಸಿಟೆಟ್ರಾಸೈಕ್ಲಿನ್ ಆಂಟಿಬಯೋಟಿಕ್ ಇಂಜೆಕ್ಷನ್ ನೀಡಿ.",
                "5 ದಿನಗಳ ಕಾಲ ಸತತವಾಗಿ ಮೆಲೋಕ್ಸಿಕಾಮ್ ನೋವು ನಿವಾರಕ ಚಿಕಿತ್ಸೆ ಮುಂದುವರಿಸಿ.",
                "ಗಾಯಗಳನ್ನು ಪೊಟ್ಯಾಸಿಯಮ್ ಪರ್ಮಾಂಗನೇಟ್ ದ್ರಾವಣದಿಂದ ತೊಳೆದು ಆಂಟಿಸೆಪ್ಟಿಕ್ ಸಿಂಪಡಿಸಿ.",
                "5 ಕಿ.ಮೀ ವ್ಯಾಪ್ತಿಯಲ್ಲಿರುವ ಎಲ್ಲಾ ಆರೋಗ್ಯಕರ ಹಸುಗಳಿಗೆ ತಕ್ಷಣವೇ ರಿಂಗ್ ವ್ಯಾಕ್ಸಿನೇಷನ್ ಮಾಡಿಸಿ."
            ],
            "treatment_steps_hi": [
                "कम से कम 28 दिनों का सख्त क्वारंटाइन एवं बाड़े का 2% ब्लीच से सैनिटाइजेशन करें।",
                "निमोनिया और गंभीर संक्रमण रोकने हेतु लॉन्ग-एक्टिंग ऑक्सीटेट्रासाइक्लिन एंटीबायोटिक लगवाएं।",
                "5 दिनों तक लगातार मेलोक्सिकैम या दर्द निवारक इंजेक्शन दें।",
                "घावों को हल्के पोटाश के पानी से धोकर एंटीसेप्टिक स्प्रे करें।",
                "5 किमी के दायरे में आने वाले सभी स्वस्थ पशुओं को तुरंत रिंग टीकाकरण करवाएं।"
            ]
        }
    else:
        # Grade 3: Severe
        return {
            "score": severity_score,
            "grade_num": 3,
            "grade_label_en": "Grade 3: Severe (Stage 3 - Generalized Acute Ulcerative)",
            "grade_label_kn": "ಗ್ರೇಡ್ 3: ತೀವ್ರ / ಗಂಭೀರ (ಹಂತ 3 - ತೀವ್ರ ಹುಣ್ಣುಗಳು)",
            "grade_label_hi": "ग्रेड 3: गंभीर / अति-संवेदनशील (स्टेज 3 - गहरे छाले)",
            "stage_en": "Severe / Acute Generalized",
            "stage_kn": "ಗಂಭೀರ / ತೀವ್ರ ಹರಡುವಿಕೆ",
            "stage_hi": "गंभीर / अत्यधिक फैलाव",
            "badge_color": "#DC2626",
            "badge_bg": "#FEE2E2",
            "badge_text": "GRADE 3: CRITICAL SEVERE INFECTION",
            "coverage_pct": coverage_pct,
            "necrotic_pct": necrotic_pct,
            "prognosis_en": "Critical / Guarded (<50% Recovery; High Complication Risk)",
            "prognosis_kn": "ಅತ್ಯಂತ ಗಂಭೀರ (ಶೇ. <50 ಚೇತರಿಕೆ; ಹೆಚ್ಚಿನ ಅಪಾಯ)",
            "prognosis_hi": "अत्यंत गंभीर (<50% स्वस्थ होने की दर; उच्च जोखिम)",
            "quarantine_days": 42,
            "clinical_summary_en": f"Extensive confluent cutaneous ulcerations covering {coverage_pct}% of surface with {necrotic_pct}% necrotic core density. Generalized systemic toxemia, high fever, and risk of asphyxia or death.",
            "clinical_summary_kn": f"ಶೇ. {coverage_pct} ರಷ್ಟು ವ್ಯಾಪಕ ಹುಣ್ಣುಗಳು ಮತ್ತು ಶೇ. {necrotic_pct} ರಷ್ಟು ನೆಕ್ರೋಟಿಕ್ ಗಾಯಗಳು ಉಂಟಾಗಿವೆ. ತೀವ್ರ ಜ್ವರ ಮತ್ತು ಉಸಿರಾಟದ ತೊಂದರೆ ಇರುವ ಕಾರಣ ತುರ್ತು ಚಿಕಿತ್ಸೆ ಅನಿವಾರ್ಯ.",
            "clinical_summary_hi": f"{coverage_pct}% त्वचा पर गंभीर रूप से घाव फैल चुके हैं तथा {necrotic_pct}% गहरे नेक्रोटिक छाले हैं। तेज बुखार और सांस की तकलीफ के कारण तत्काल आपातकालीन देखभाल आवश्यक है।",
            "treatment_steps_en": [
                "EMERGENCY DISPATCH: Call National Animal Helpline (1962) or nearest Veterinary Polyclinic immediately.",
                "Administer intravenous balanced fluid resuscitation (Ringer's Lactate / Dextrose Saline) for dehydration and toxemia.",
                "Intensive antimicrobial regimen (Ceftiofur sodium 2.2 mg/kg or Enrofloxacin) + IV Flunixin meglumine for acute pyrexia.",
                "Daily surgical debridement of necrotic sloughs ('sitfasts') with larvicidal spray to prevent myiasis.",
                "Mandatory 42-day quarantine cordon; ban all cattle transit within a 10 km containment radius."
            ],
            "treatment_steps_kn": [
                "ತುರ್ತು ಪಶು ವೈದ್ಯಕೀಯ ಸೇವೆ: ತಕ್ಷಣವೇ 1962 ಉಚಿತ ಆಂಬ್ಯುಲೆನ್ಸ್ ಅಥವಾ ಹತ್ತಿರದ ಪಾಲಿಕ್ಲಿನಿಕ್‌ಗೆ ಕರೆ ಮಾಡಿ.",
                "ನಿರ್ಜಲೀಕರಣ ತಡೆಯಲು ಇಂಟ್ರಾವೀನಸ್ (IV) ರಿಂಗರ್ಸ್ ಲ್ಯಾಕ್ಟೇಟ್ ಅಥವಾ ಗ್ಲೂಕೋಸ್ ಡ್ರಿಪ್ಸ್ ನೀಡಿ.",
                "ತೀವ್ರ ಆಂಟಿಬಯೋಟಿಕ್ (ಸೆಫ್ಟಿಯೋಫರ್ ಅಥವಾ ಎನ್ರೋಫ್ಲೋಕ್ಸಾಸಿನ್) ಮತ್ತು ಫ್ಲುನಿಕ್ಸಿನ್ ಮೆಗ್ಲುಮಿನ್ ನೀಡಿ.",
                "ಹುಣ್ಣುಗಳಲ್ಲಿ ಹುಳು ಬೀಳದಂತೆ (Myiasis) ನಿಯಮಿತವಾಗಿ ಸ್ವಚ್ಛಗೊಳಿಸಿ ಲಾರ್ವಿಸೈಡ್ ಮುಲಾಮು ಹಚ್ಚಿ.",
                "42 ದಿನಗಳ ಕಟ್ಟುನಿಟ್ಟಿನ ಕ್ವಾರಂಟೈನ್ ಜಾರಿಗೊಳಿಸಿ 10 ಕಿ.ಮೀ ವ್ಯಾಪ್ತಿಯಲ್ಲಿ ಹಸುಗಳ ಸಾಗಾಣಿಕೆ ನಿಷೇಧಿಸಿ."
            ],
            "treatment_steps_hi": [
                "आपातकालीन सहायता: तुरंत राष्ट्रीय पशु एम्बुलेंस 1962 या नजदीकी पॉलीक्लिनिक को कॉल करें।",
                "डिहाइड्रेशन और टॉक्सिमिया से बचाने के लिए तुरंत इंट्रावीनस (IV) ग्लूकोज/ड्रिप लगवाएं।",
                "सघन एंटीबायोटिक (Ceftiofur / Enrofloxacin) एवं फ्लुनिक्सिन मेग्लुमिन का तुरंत इंजेक्शन दें।",
                "कीड़े पड़ने (Myiasis) से बचाने हेतु घावों की नियमित सफाई कर लार्वीसाइड स्प्रे छिड़कें।",
                "42 दिनों का सख्त क्वारंटाइन लागू करें एवं 10 किमी क्षेत्र में मवेशी परिवहन पर तुरंत रोक लगाएं।"
            ]
        }

def create_severity_gauge_figure(severity_score, grade_num=1):
    """Generates an interactive Plotly Gauge Indicator chart representing the severity score."""
    import plotly.graph_objects as go
    
    color_map = {
        0: "#10B981", # Green
        1: "#F59E0B", # Amber
        2: "#F97316", # Orange
        3: "#DC2626"  # Red
    }
    bar_color = color_map.get(grade_num, "#EF4444")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=severity_score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "<b>Clinical Severity Index (0 - 100)</b>", 'font': {'size': 16, 'color': '#1E293B'}},
        number={'suffix': "/100", 'font': {'size': 26, 'color': bar_color, 'family': 'Arial'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#94A3B8"},
            'bar': {'color': bar_color, 'thickness': 0.28},
            'bgcolor': "white",
            'borderwidth': 1.5,
            'bordercolor': "#CBD5E1",
            'steps': [
                {'range': [0, 15], 'color': '#ECFDF5'},
                {'range': [15, 38], 'color': '#FEF3C7'},
                {'range': [38, 68], 'color': '#FFEDD5'},
                {'range': [68, 100], 'color': '#FEE2E2'}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 3},
                'thickness': 0.75,
                'value': severity_score
            }
        }
    ))
    fig.update_layout(height=250, margin=dict(l=25, r=25, t=40, b=20))
    return fig

def create_severity_matrix_figure():
    """Generates an interactive Plotly bar chart comparing FAO/WOAH Severity Grades."""
    import plotly.graph_objects as go

    stages = ["Grade 0: Normal", "Grade 1: Mild (Stage 1)", "Grade 2: Moderate (Stage 2)", "Grade 3: Severe (Stage 3)"]
    burden_max = [0, 12, 28, 65]
    quarantine_days = [0, 21, 28, 42]
    colors_list = ["#10B981", "#F59E0B", "#F97316", "#DC2626"]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=stages,
        y=burden_max,
        name="Max Dermis Burden (%)",
        marker_color=colors_list,
        text=[f"{v}%" for v in burden_max],
        textposition="outside"
    ))
    fig.add_trace(go.Scatter(
        x=stages,
        y=quarantine_days,
        name="Quarantine (Days)",
        mode="lines+markers+text",
        text=[f"{d}d" for d in quarantine_days],
        textposition="top center",
        line=dict(color="#1E293B", width=2.5, dash="dot"),
        marker=dict(size=8, color="#1E293B")
    ))
    fig.update_layout(
        title="<b>FAO / WOAH LSD Clinical Severity & Quarantine Matrix</b>",
        xaxis_title="Clinical Severity Grade",
        yaxis_title="Metric Scale (% / Days)",
        height=380,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

