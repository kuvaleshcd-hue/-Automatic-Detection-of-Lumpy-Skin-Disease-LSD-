#!/usr/bin/env python3
"""
Clinical Differential Diagnosis & Rule-Out Engine for Bovine Lumpy Skin Disease (LSD)
Implements objective multi-disease discriminative triage aligned with FAO, WOAH (OIE),
and Merck Veterinary Guidelines.

Differentiates Lumpy Skin Disease (Capripoxvirus) from its primary clinical look-alikes:
  1. Pseudo-Lumpy Skin Disease / Bovine Herpes Mammillitis (BoHV-2)
  2. Bovine Dermatophilosis / Senkobo Disease (Dermatophilus congolensis)
  3. Ringworm / Bovine Dermatophytosis (Trichophyton verrucosum)
  4. Bovine Papillomatosis / Cutaneous Warts (Bovine Papillomavirus - BPV)
  5. Insect Bite Hypersensitivity / Acute Urticaria
"""

import numpy as np

# Comprehensive Clinical Knowledge Base for Bovine Dermatological Differentials
DIFFERENTIAL_PROFILES = {
    "lsd": {
        "id": "lsd",
        "name_en": "Lumpy Skin Disease (LSD)",
        "name_kn": "ಚರ್ಮ ಗಂಟು ರೋಗ (LSD)",
        "name_hi": "लंपी त्वचा रोग (LSD)",
        "pathogen": "Capripoxvirus (LSDV / Neethling strain)",
        "family": "Poxviridae",
        "lesion_type_en": "Firm, round circumscribed intradermal nodules (2–5 cm) through full-thickness dermis; central necrotic plug ('sitfast') sloughs leaving deep crater ulcers.",
        "lesion_type_kn": "ಚರ್ಮದ ಪೂರ್ಣ ಆಳದವರೆಗೆ ಹರಡುವ 2-5 ಸೆಂ.ಮೀ ದುಂಡಗಿನ ಗಟ್ಟಿಯಾದ ಗಂಟುಗಳು; ಮಧ್ಯಭಾಗದಲ್ಲಿ ನೆಕ್ರೋಟಿಕ್ ಪ್ಲಗ್ ಉಂಟಾಗಿ ಆಳವಾದ ಹುಣ್ಣುಗಳಾಗುತ್ತವೆ.",
        "lesion_type_hi": "त्वचा की पूरी गहराई तक फैली 2-5 सेमी गोल सख्त गांठें; केंद्र में गहरे नेक्रोटिक घाव ('सिटफास्ट') बनते हैं।",
        "predilection_en": "Generalized over body, head, neck, perineum, scrotum, and udder.",
        "predilection_kn": "ದೇಹದಾದ್ಯಂತ, ತಲೆ, ಕುತ್ತಿಗೆ, ಕೆಚ್ಚಲು ಮತ್ತು ಕಾಲುಗಳು.",
        "predilection_hi": "पूरे शरीर, सिर, गर्दन, थन, अंडकोष और पैरों पर।",
        "pyrexia_fever": "High (40.0°C – 41.5°C / 104°F – 106.7°F), biphasic lasting 4–14 days",
        "lymphadenopathy": "Severe, bilateral enlargement of prescapular & precrural lymph nodes (4–10x)",
        "contagion": "High (Mechanical: Biting flies Stomoxys, mosquitoes Aedes, ticks)",
        "mortality": "Morbidity: 5–45% | Mortality: 1–10% (can exceed in naive herds)",
        "confirmatory_test": "Real-Time PCR (Capripoxvirus RPO30 / P32 gene); Viral Isolation",
        "pathognomonic_sign_en": "Inverted conical necrotic plug ('sitfast') with profound prescapular lymphadenopathy.",
        "pathognomonic_sign_kn": "ಆಳವಾದ ನೆಕ್ರೋಟಿಕ್ ಗುಂಡಿ ಗಾಯಗಳು ಮತ್ತು ಕುತ್ತಿಗೆಯ ಬಳಿ ದುಗ್ಧರಸ ಗ್ರಂಥಿಗಳ ತೀವ್ರ ಊತ.",
        "pathognomonic_sign_hi": "गहरे नेक्रोटिक गड्ढे ('सिटफास्ट') एवं गर्दन के पास लिम्फ नोड्स में भारी सूजन।",
        "risk_color": "#EF4444"
    },
    "pseudo_lsd": {
        "id": "pseudo_lsd",
        "name_en": "Pseudo-Lumpy Skin Disease (Allerton / Mammillitis)",
        "name_kn": "ಸ್ಯೂಡೋ-ಚರ್ಮ ಗಂಟು ರೋಗ (ಬೋವೈನ್ ಹರ್ಪಿಸ್)",
        "name_hi": "स्यूडो-लंपी त्वचा रोग (हर्पीस मैमीलाइटिस)",
        "pathogen": "Bovine Herpesvirus 2 (BoHV-2)",
        "family": "Herpesviridae",
        "lesion_type_en": "Superficial circular plaques with central depression ('horseshoe' or ring lesions); epidermal only, non-necrotic, does not invade subcutis; resolves in 10–18 days.",
        "lesion_type_kn": "ಮೇಲ್ಮೈ ಮಟ್ಟದ ವೃತ್ತಾಕಾರದ ಚಪ್ಪಟೆ ಗಾಯಗಳು ('ಕುದುರೆ ಲಾಳ' ಆಕಾರ); ಆಳವಾದ ಹುಣ್ಣುಗಳಾಗುವುದಿಲ್ಲ; 10-18 ದಿನಗಳಲ್ಲಿ ಗುಣಮುಖ.",
        "lesion_type_hi": "सतही गोल चकत्ते ('घोड़े की नाल' के आकार के घाव); केवल ऊपरी त्वचा पर, गहरे घाव नहीं; 10-18 दिनों में ठीक।",
        "predilection_en": "Primarily localized to teats, udder, and perineum; rare on torso.",
        "predilection_kn": "ಮುಖ್ಯವಾಗಿ ಕೆಚ್ಚಲು ಮತ್ತು ಮೊಲೆತೊಟ್ಟುಗಳ ಭಾಗದಲ್ಲಿ ಮಾತ್ರ.",
        "predilection_hi": "मुख्यतः थन, अयन और जननांगों के आसपास सीमित।",
        "pyrexia_fever": "Mild or transient (< 39.5°C), often afebrile",
        "lymphadenopathy": "Absent or very mild localized swelling",
        "contagion": "Moderate (Milker hands, milking machines, mechanical vectors)",
        "mortality": "0% mortality; transient drop in milk yield",
        "confirmatory_test": "PCR for BoHV-2; Negative for Capripoxvirus PCR",
        "pathognomonic_sign_en": "Superficial depressed horseshoe plaques restricted to teats/udder without deep necrosis.",
        "pathognomonic_sign_kn": "ಕೆಚ್ಚಲಿನ ಮೇಲೆ ಮಾತ್ರ ಸೀಮಿತವಾದ ಕುದುರೆ ಲಾಳದ ಆಕಾರದ ಮೇಲ್ಮೈ ಗಾಯಗಳು.",
        "pathognomonic_sign_hi": "केवल थन पर सीमित घोड़े की नाल जैसे सतही चकत्ते, कोई गहरी सड़न नहीं।",
        "risk_color": "#F59E0B"
    },
    "dermatophilosis": {
        "id": "dermatophilosis",
        "name_en": "Bovine Dermatophilosis (Senkobo Disease)",
        "name_kn": "ಬೋವೈನ್ ಡರ್ಮಟೊಫಿಲೋಸಿಸ್ (ಬಣ್ಣದ ಕುಂಚ ಗಾಯ)",
        "name_hi": "बोवाइन डर्मेटोफाइलोसिस (ब्रश जैसी पपड़ी)",
        "pathogen": "Dermatophilus congolensis (Actinomycete)",
        "family": "Dermatophilaceae (Gram-positive bacterium)",
        "lesion_type_en": "Exudative serous dermatitis with matted hair forming 'paint-brush' crusts; plucking scabs reveals raw, moist, bleeding granulating surface without discrete nodule mass.",
        "lesion_type_kn": "ಕೂದಲು ಅಂಟಿಕೊಂಡು ಬಣ್ಣದ ಕುಂಚದಂತಾಗುವ ಗಾಯಗಳು; ಕಜ್ಜಿ ತೆಗೆದರೆ ಕೆಂಪು ರಕ್ತಸ್ರಾವದ ಚರ್ಮ ಕಾಣಿಸುತ್ತದೆ.",
        "lesion_type_hi": "गीली पपड़ीदार त्वचा जिसमें बाल ब्रश की तरह चिपक जाते हैं; पपड़ी हटाने पर खून और कच्चा घाव दिखता है।",
        "predilection_en": "Dorsum (backline), withers, rump, and head (rain-exposed areas).",
        "predilection_kn": "ಬೆನ್ನು, ಹೆಗಲು ಮತ್ತು ಮಳೆಯ ನೀರು ಬೀಳುವ ದೇಹದ ಮೇಲ್ಭಾಗ.",
        "predilection_hi": "पीठ, कंधे और सिर के ऊपरी भाग पर (बारिश के संपर्क वाले क्षेत्र)।",
        "pyrexia_fever": "Usually absent; mild in severe acute generalized forms",
        "lymphadenopathy": "Absent",
        "contagion": "High in humid/rainy seasons with Amblyomma ticks and skin trauma",
        "mortality": "Low (< 1%), but causes severe emaciation and hide damage",
        "confirmatory_test": "Giemsa stain of crushed scab: branching filaments with parallel cocci ('railroad tracks')",
        "pathognomonic_sign_en": "Matted paint-brush crusts leaving bleeding surface when detached; history of heavy rain/ticks.",
        "pathognomonic_sign_kn": "ಬ್ರಶ್‌ನಂತೆ ಅಂಟಿಕೊಂಡ ಕೂದಲು ಮತ್ತು ಕಜ್ಜಿ ಎಳೆದಾಗ ರಕ್ತ ಸೋರುವುದು; ಮಳೆಗಾಲದ ಹಿನ್ನೆಲೆ.",
        "pathognomonic_sign_hi": "ब्रश की तरह चिपके बाल और पपड़ी खींचने पर खून निकलना; बारिश या नमी का इतिहास।",
        "risk_color": "#F97316"
    },
    "ringworm": {
        "id": "ringworm",
        "name_en": "Ringworm (Bovine Dermatophytosis)",
        "name_kn": "ರಿಂಗ್‌ವರ್ಮ್ / ಗಜಕರ್ಣ (ಶಿಲೀಂಧ್ರ ಸೋಂಕು)",
        "name_hi": "दाद / रिंगवर्म (फंगल संक्रमण)",
        "pathogen": "Trichophyton verrucosum",
        "family": "Arthrodermataceae (Dermatophyte fungus)",
        "lesion_type_en": "Circular, circumscribed alopecic patches (1–4 cm) covered with thick, asbestos-like grayish-white scales; non-pruritic, non-painful, no nodules, no deep crater.",
        "lesion_type_kn": "ದುಂಡಗಿನ ಬೂದು-ಬಿಳಿ ಬಣ್ಣದ ಸುಣ್ಣದಂತಿರುವ ಚರ್ಮದ ಕಲೆಗಳು; ಕೂದಲು ಉದುರುವುದು; ಯಾವುದೇ ನೋವು ಅಥವಾ ಆಳವಾದ ಗಂಟುಗಳಿಲ್ಲ.",
        "lesion_type_hi": "गोल, सफेद-धूसर पपड़ीदार चकत्ते; बाल झड़ना; कोई तेज दर्द या गांठ नहीं।",
        "predilection_en": "Periocular (around eyes), muzzle, ears, and neck; common in calves/housed cattle.",
        "predilection_kn": "ಕಣ್ಣುಗಳ ಸುತ್ತ, ಕಿವಿಗಳು ಮತ್ತು ಕುತ್ತಿಗೆಯ ಭಾಗ.",
        "predilection_hi": "आंखों के चारों ओर, थूथन, कान और गर्दन पर।",
        "pyrexia_fever": "Absent (100% afebrile)",
        "lymphadenopathy": "Absent",
        "contagion": "High through direct contact, halters, and barn woodwork",
        "mortality": "0% mortality; spontaneous regression over 2–4 months",
        "confirmatory_test": "10% KOH wet mount showing fungal ectothrix chains; Wood's lamp",
        "pathognomonic_sign_en": "Asbestos-like circular grayish crust around eyes and neck without fever or pain.",
        "pathognomonic_sign_kn": "ಕಣ್ಣುಗಳ ಸುತ್ತ ಬೂದು-ಬಿಳಿ ಸುಣ್ಣದಂತಹ ದುಂಡನೆಯ ಗುರುತು, ಯಾವುದೇ ಜ್ವರವಿರುವುದಿಲ್ಲ.",
        "pathognomonic_sign_hi": "आंखों के आसपास चूने जैसी गोल सफेद पपड़ी, कोई बुखार या दर्द नहीं।",
        "risk_color": "#3B82F6"
    },
    "papillomatosis": {
        "id": "papillomatosis",
        "name_en": "Bovine Papillomatosis (Cutaneous Warts)",
        "name_kn": "ಬೋವೈನ್ ಪಾಪಿಲೋಮ (ಚರ್ಮದ ನರಲಿಗಳು / ವಾರ್ಟ್ಸ್)",
        "name_hi": "बोवाइन पैपिलोमा (मस्से / वार्ट्स)",
        "pathogen": "Bovine Papillomavirus (BPV-1, BPV-2)",
        "family": "Papillomaviridae",
        "lesion_type_en": "Verrucous, cauliflower-like or pedunculated horny epidermal proliferations; dry, firm, non-inflammatory, non-ulcerated (unless traumatized); no systemic illness.",
        "lesion_type_kn": "ಹೂಕೋಸಿನ ಆಕಾರದ ಒಣ ಗಟ್ಟಿಯಾದ ನರಲಿಗಳು (ಮೋಲ್); ಉರಿಯೂತ ಅಥವಾ ಕೀವು ಇರುವುದಿಲ್ಲ.",
        "lesion_type_hi": "फूलगोभी के आकार के सूखे सख्त मस्से; कोई सूजन, बुखार या पस नहीं।",
        "predilection_en": "Head, neck, eyelids, teats, and dewlap; common in young cattle.",
        "predilection_kn": "ತಲೆ, ಕುತ್ತಿಗೆ, ಕಣ್ಣಿನ ರೆಪ್ಪೆ ಮತ್ತು ಕೆಚ್ಚಲು.",
        "predilection_hi": "सिर, गर्दन, पलकों और थन पर।",
        "pyrexia_fever": "Absent (100% afebrile)",
        "lymphadenopathy": "Absent",
        "contagion": "Moderate through minor skin abrasions and equipment",
        "mortality": "0% mortality; self-limiting benign neoplasia",
        "confirmatory_test": "Histopathology (hyperkeratosis, acanthosis); BPV PCR",
        "pathognomonic_sign_en": "Dry, exophytic cauliflower-like fibrous growths without fever or systemic toxemia.",
        "pathognomonic_sign_kn": "ಹೂಕೋಸಿನಂತಿರುವ ಒಣ ನರಲಿಗಳು, ಯಾವುದೇ ಜ್ವರ ಅಥವಾ ಆಂತರಿಕ ಕಾಯಿಲೆ ಇರುವುದಿಲ್ಲ.",
        "pathognomonic_sign_hi": "सूखे फूलगोभी जैसे सख्त मस्से, बिना किसी बुखार या बीमारी के।",
        "risk_color": "#8B5CF6"
    },
    "urticaria": {
        "id": "urticaria",
        "name_en": "Insect Bite Hypersensitivity / Acute Urticaria",
        "name_kn": "ಕೀಟ ಕಡಿತದ ಅಲರ್ಜಿ / ಉರ್ಟಿಕೇರಿಯಾ (ಗುಳ್ಳೆಗಳು)",
        "name_hi": "कीट के काटने की एलर्जी / पित्ती (अर्टिकेरिया)",
        "pathogen": "Allergic / Anaphylactoid (Culicoides, Simuliidae, biting midges)",
        "family": "Immune-mediated Hypersensitivity",
        "lesion_type_en": "Transient flat-topped edematous plaques/wheals (1–5 cm); pits on digital pressure; acute onset with pruritus; rapidly resolves within 24–48 hours with antihistamines.",
        "lesion_type_kn": "ಹಠಾತ್ ಕಾಣಿಸಿಕೊಳ್ಳುವ ತುರಿಕೆ ಉಂಟುಮಾಡುವ ಚಪ್ಪಟೆ ಗುಳ್ಳೆಗಳು; 24-48 ಗಂಟೆಗಳಲ್ಲಿ ಮಾತ್ರೆಗಳಿಂದ ತಕ್ಷಣ ಮಾಯವಾಗುತ್ತವೆ.",
        "lesion_type_hi": "अचानक निकलने वाले खुजलीदार चपटे चकत्ते; एंटी-एलर्जी दवा से 24-48 घंटों में गायब।",
        "predilection_en": "Neck, flanks, eyelids, muzzle, and dorsum.",
        "predilection_kn": "ಕುತ್ತಿಗೆ, ಹೊಟ್ಟೆಯ ಪಾರ್ಶ್ವ ಮತ್ತು ಮುಖ.",
        "predilection_hi": "गर्दन, पेट के किनारे और चेहरे पर।",
        "pyrexia_fever": "Absent (Afebrile)",
        "lymphadenopathy": "Absent",
        "contagion": "Non-contagious (0% contagion)",
        "mortality": "0% mortality",
        "confirmatory_test": "Rapid therapeutic diagnostic response to IV/IM antihistamine & dexamethasone",
        "pathognomonic_sign_en": "Transient itchy wheals pitting on pressure that completely vanish within 24–48 hours.",
        "pathognomonic_sign_kn": "ಒತ್ತಿದರೆ ಗುಂಡಿ ಬೀಳುವ ತುರಿಕೆಯ ಗುಳ್ಳೆಗಳು, 24 ಗಂಟೆಯಲ್ಲಿ ತಾನಾಗಿಯೇ ಅಥವಾ ಚುಚ್ಚುಮದ್ದಿನಿಂದ ಕಡಿಮೆಯಾಗುತ್ತವೆ.",
        "pathognomonic_sign_hi": "दबाने पर दबने वाले खुजलीदार चकत्ते, जो 24-48 घंटे में पूरी तरह ठीक हो जाते हैं।",
        "risk_color": "#10B981"
    }
}

def compute_differential_diagnosis(lsd_prob, is_lsd=True, heatmap=None, clinical_signs=None):
    """
    Computes objective differential diagnosis probability distribution across the 6 major bovine skin conditions.
    
    Parameters:
        lsd_prob (float): Model predicted LSD probability (0.0 to 1.0).
        is_lsd (bool): Binary classification decision.
        heatmap (np.ndarray): 2D Grad-CAM activation matrix.
        clinical_signs (dict): Optional on-field clinical signs observed by farmer/vet:
            - 'fever_high': bool (Body temperature > 104°F / 40°C)
            - 'lymph_swollen': bool (Prescapular / precrural lymph node enlargement)
            - 'teats_only': bool (Lesions restricted solely to teats/udder)
            - 'paintbrush_scab': bool (Matted hair forming crusts leaving bleeding surface)
            - 'asbestos_scale': bool (Circular chalky/gray scale around eyes without fever)
            - 'cauliflower_warts': bool (Dry horny cauliflower growths)
            - 'transient_wheals': bool (Itchy hives that appeared overnight)

    Returns:
        dict: Multi-differential diagnostic breakdown, suspicion scores, and rule-out recommendations.
    """
    p_lsd_raw = float(lsd_prob)
    
    # 1. Base priors from CNN visual attention & image classification
    if p_lsd_raw >= 0.70:
        scores = {
            "lsd": p_lsd_raw * 100.0,
            "pseudo_lsd": max(3.0, (1.0 - p_lsd_raw) * 55.0 + 12.0),
            "dermatophilosis": max(2.0, (1.0 - p_lsd_raw) * 40.0 + 8.0),
            "ringworm": max(1.5, (1.0 - p_lsd_raw) * 30.0 + 4.0),
            "papillomatosis": max(1.0, (1.0 - p_lsd_raw) * 20.0 + 3.0),
            "urticaria": max(1.0, (1.0 - p_lsd_raw) * 25.0 + 2.0)
        }
    elif p_lsd_raw >= 0.40:
        # Borderline indeterminate case: High differential competition
        scores = {
            "lsd": p_lsd_raw * 100.0,
            "pseudo_lsd": 38.0,
            "dermatophilosis": 29.0,
            "ringworm": 22.0,
            "papillomatosis": 16.0,
            "urticaria": 18.0
        }
    else:
        # Negative for LSD: Likely normal or one of the benign differentials
        scores = {
            "lsd": max(1.0, p_lsd_raw * 100.0),
            "pseudo_lsd": 8.0,
            "dermatophilosis": 12.0,
            "ringworm": 15.0,
            "papillomatosis": 9.0,
            "urticaria": 7.0
        }

    # 2. Refine scores with Grad-CAM spatial telemetry if heatmap is provided
    if heatmap is not None and is_lsd:
        h_arr = np.array(heatmap, dtype=np.float32)
        if np.max(h_arr) > 0:
            h_arr = h_arr / np.max(h_arr)
        
        # Deep necrotic core focus (activation >= 0.72) is characteristic of LSD sitfasts
        necrotic_ratio = float(np.mean(h_arr >= 0.72))
        lesion_ratio = float(np.mean(h_arr >= 0.38))

        if necrotic_ratio > 0.08:
            scores["lsd"] = min(99.4, scores["lsd"] + 8.0)
            scores["pseudo_lsd"] = max(1.5, scores["pseudo_lsd"] - 6.0)
            scores["ringworm"] = max(1.0, scores["ringworm"] - 5.0)
        elif lesion_ratio > 0.25 and necrotic_ratio < 0.03:
            # Diffuse shallow attention: increases probability of Dermatophilosis or Pseudo-LSD
            scores["dermatophilosis"] += 6.0
            scores["pseudo_lsd"] += 4.0

    # 3. Clinical Signs Bayesian Multiplier (If provided by clinician)
    if clinical_signs:
        if clinical_signs.get("fever_high"):
            scores["lsd"] *= 1.45
            scores["pseudo_lsd"] *= 0.65
            scores["ringworm"] *= 0.10
            scores["papillomatosis"] *= 0.05
            scores["urticaria"] *= 0.15
        
        if clinical_signs.get("lymph_swollen"):
            scores["lsd"] *= 1.50
            scores["pseudo_lsd"] *= 0.40
            scores["ringworm"] *= 0.05
            scores["papillomatosis"] *= 0.05
            scores["urticaria"] *= 0.10

        if clinical_signs.get("teats_only"):
            scores["pseudo_lsd"] *= 2.80
            scores["lsd"] *= 0.35

        if clinical_signs.get("paintbrush_scab"):
            scores["dermatophilosis"] *= 3.10
            scores["lsd"] *= 0.40

        if clinical_signs.get("asbestos_scale"):
            scores["ringworm"] *= 3.50
            scores["lsd"] *= 0.30

        if clinical_signs.get("cauliflower_warts"):
            scores["papillomatosis"] *= 4.00
            scores["lsd"] *= 0.20

        if clinical_signs.get("transient_wheals"):
            scores["urticaria"] *= 3.80
            scores["lsd"] *= 0.25

    # 4. Normalize to valid probabilistic percentage distribution
    total_val = sum(scores.values())
    probs = {}
    for k, v in scores.items():
        probs[k] = round((v / total_val) * 100.0, 1)

    # Sort descending
    sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    primary_id = sorted_probs[0][0]
    runner_up_id = sorted_probs[1][0] if len(sorted_probs) > 1 else "pseudo_lsd"

    primary_diff = DIFFERENTIAL_PROFILES[primary_id]
    runner_up_diff = DIFFERENTIAL_PROFILES[runner_up_id]

    # Clinical Rule-Out confidence
    confidence_margin = round(probs[primary_id] - probs[runner_up_id], 1)
    
    if confidence_margin >= 45.0:
        rule_out_confidence = "Definitive / High Confidence Rule-Out"
        rule_out_color = "#10B981"
    elif confidence_margin >= 20.0:
        rule_out_confidence = "Probable / Moderate Confidence"
        rule_out_color = "#F59E0B"
    else:
        rule_out_confidence = "Equivocal / Laboratory PCR Confirmation Required"
        rule_out_color = "#EF4444"

    return {
        "primary_id": primary_id,
        "primary_profile": primary_diff,
        "runner_up_id": runner_up_id,
        "runner_up_profile": runner_up_diff,
        "probabilities": probs,
        "sorted_rankings": sorted_probs,
        "confidence_margin": confidence_margin,
        "rule_out_confidence": rule_out_confidence,
        "rule_out_color": rule_out_color,
        "is_lsd_primary": (primary_id == "lsd"),
        "all_profiles": DIFFERENTIAL_PROFILES
    }

def create_differential_comparison_bar(diff_results, lang="en"):
    """
    Generates a horizontal Plotly bar chart illustrating differential diagnostic suspicion percentages.
    """
    import plotly.graph_objects as go

    sorted_ranks = diff_results["sorted_rankings"]
    names = []
    values = []
    bar_colors = []

    for disease_id, prob in reversed(sorted_ranks):
        prof = DIFFERENTIAL_PROFILES[disease_id]
        lbl = prof.get(f"name_{lang}", prof["name_en"])
        names.append(lbl)
        values.append(prob)
        bar_colors.append(prof["risk_color"])

    fig = go.Figure(go.Bar(
        x=values,
        y=names,
        orientation='h',
        marker=dict(color=bar_colors, line=dict(color='#0F172A', width=1)),
        text=[f"<b>{v:.1f}%</b>" for v in values],
        textposition='outside'
    ))

    title_text = {
        "en": "<b>Bovine Dermatological Differential Suspicion Index (%)</b>",
        "kn": "<b>ಪಶು ಚರ್ಮ ರೋಗಗಳ ಭೇದಾತ್ಮಕ ರೋಗನಿರ್ಣಯ ಸೂಚ್ಯಂಕ (%)</b>",
        "hi": "<b>बोवाइन त्वचा रोग विभेदक निदान सूचकांक (%)</b>"
    }.get(lang, "<b>Bovine Dermatological Differential Suspicion Index (%)</b>")

    fig.update_layout(
        title=title_text,
        xaxis=dict(title="Probability / Clinical Suspicion Score (%)", range=[0, max(values) + 15]),
        yaxis=dict(autorange=True),
        height=320,
        margin=dict(l=20, r=30, t=40, b=30)
    )
    return fig

def create_differential_radar_chart(diff_results, lang="en"):
    """
    Generates an interactive Plotly Radar (Spider) chart comparing LSD vs top look-alikes across 5 clinical axes.
    """
    import plotly.graph_objects as go

    categories = [
        "Lesion Depth & Hardness",
        "High Pyrexia / Fever",
        "Lymphadenopathy (Swollen Nodes)",
        "Necrotic Slough / Ulcer",
        "Contagious Transmission"
    ] if lang == "en" else (
        [
            "ಗಾಯದ ಆಳ & ಗಟ್ಟಿತನ",
            "ಅಧಿಕ ಜ್ವರ",
            "ದುಗ್ಧರಸ ಗ್ರಂಥಿಗಳ ಊತ",
            "ನೆಕ್ರೋಟಿಕ್ ಹುಣ್ಣುಗಳು",
            "ಸೋಂಕು ಹರಡುವಿಕೆ"
        ] if lang == "kn" else [
            "घाव की गहराई व कठोरता",
            "तेज बुखार",
            "लिम्फ नोड्स में सूजन",
            "नेक्रोटिक घाव / छाले",
            "संक्रमण प्रसार गति"
        ]
    )

    # 5-axis clinical scoring (scale 1 to 10)
    axis_scores = {
        "lsd": [9.5, 9.8, 9.6, 9.2, 9.0],
        "pseudo_lsd": [3.0, 2.5, 2.0, 1.5, 5.5],
        "dermatophilosis": [4.0, 2.0, 1.5, 6.0, 7.5],
        "ringworm": [2.0, 0.5, 0.5, 1.0, 6.5],
        "papillomatosis": [5.5, 0.5, 0.5, 0.5, 3.5],
        "urticaria": [2.5, 0.5, 0.5, 0.5, 0.5]
    }

    fig = go.Figure()

    # Always plot LSD
    fig.add_trace(go.Scatterpolar(
        r=axis_scores["lsd"],
        theta=categories,
        fill='toself',
        name='Lumpy Skin Disease (LSD)',
        line_color='#EF4444',
        fillcolor='rgba(239, 68, 68, 0.25)'
    ))

    # Plot top competitor
    runner_id = diff_results["runner_up_id"]
    runner_prof = DIFFERENTIAL_PROFILES[runner_id]
    runner_name = runner_prof.get(f"name_{lang}", runner_prof["name_en"])

    fig.add_trace(go.Scatterpolar(
        r=axis_scores[runner_id],
        theta=categories,
        fill='toself',
        name=f"Look-alike: {runner_name}",
        line_color=runner_prof["risk_color"],
        fillcolor='rgba(245, 158, 11, 0.2)'
    ))

    chart_title = {
        "en": "<b>Clinical Biomarker Radar: LSD vs Closest Differential</b>",
        "kn": "<b>ಕ್ಲಿನಿಕಲ್ ಹೋಲಿಕೆ ರೇಡಾರ್: LSD vs ಇತರ ಸಂಭಾವ್ಯ ರೋಗಗಳು</b>",
        "hi": "<b>क्लिनिकल बायोमार्कर रडार: लंपी रोग बनाम संभावित विकल्प</b>"
    }.get(lang, "<b>Clinical Biomarker Radar: LSD vs Closest Differential</b>")

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 10], tickfont=dict(size=9))
        ),
        title=chart_title,
        height=320,
        margin=dict(l=40, r=40, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    return fig
