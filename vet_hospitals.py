"""
Veterinary Hospitals, Emergency Polyclinics, and Mobile Units Directory
Provides verified clinical facilities with geolocation, distance calculation,
and emergency dispatch details for bovine emergencies including Lumpy Skin Disease (LSD).
"""

import math
import pandas as pd

DISTRICT_COORDINATES = {
    "Haveri": (14.7974, 75.3986),
    "Bengaluru Urban": (12.9716, 77.5946),
    "Bengaluru Rural": (13.2385, 77.5458),
    "Dharwad / Hubballi": (15.3647, 75.1240),
    "Mysuru": (12.2958, 76.6394),
    "Belagavi": (15.8497, 74.4977),
    "Shivamogga": (13.9299, 75.5681),
    "Hassan": (13.0033, 76.1004),
    "Tumakuru": (13.3379, 77.1173),
    "Mandya": (12.5244, 76.8958),
    "Kalaburagi": (17.3297, 76.8343),
    "Vijayapura": (16.8302, 75.7100),
    "Ballari": (15.1394, 76.9214),
    "Udupi / Mangaluru": (13.3409, 74.7421),
    "Davangere": (14.4644, 75.9218),
    "Kolar": (13.1367, 78.1291),
    "Ahmedabad (Gujarat)": (23.0225, 72.5714),
    "Jaipur (Rajasthan)": (26.9124, 75.7873),
    "Pune (Maharashtra)": (18.5204, 73.8567),
    "National HQ / New Delhi": (28.6139, 77.2090)
}

VET_HOSPITALS_DB = [
    # Haveri District (Major Dairy Outbreak Hub)
    {
        "id": "VET-HAV-01",
        "name": "District Veterinary Polyclinic & Hospital, Haveri",
        "name_kn": "ಜಿಲ್ಲಾ ಪಶು ಪಾಲಿಕ್ಲಿನಿಕ್ ಮತ್ತು ಆಸ್ಪತ್ರೆ, ಹಾವೇರಿ",
        "name_hi": "जिला पशु पॉलीक्लिनिक एवं अस्पताल, हावेरी",
        "type": "District Polyclinic (24x7)",
        "district": "Haveri",
        "state": "Karnataka",
        "lat": 14.8012,
        "lon": 75.4021,
        "address": "Opposite Zilla Panchayat Office, PB Road, Haveri, Karnataka 581110",
        "phone": "+91-8375-232440",
        "emergency_phone": "1962",
        "hours": "24x7 Emergency Inpatient / Day Outpatient 8:00 AM - 6:00 PM",
        "doctor": "Dr. Mallikarjun B. Hiremath, Senior Veterinary Officer",
        "lsd_services": [
            "LSD Goat Pox / Neethling Vaccine Stock",
            "Emergency IV Fluid & Meloxicam Administration",
            "Isolation Pen Facilities",
            "Nodule Biopsy & Sample Cold Chain to IAH&VB"
        ],
        "bed_capacity": 35
    },
    {
        "id": "VET-HAV-02",
        "name": "Government Veterinary Hospital, Ranebennur",
        "name_kn": "ಸರ್ಕಾರಿ ಪಶು ಆಸ್ಪತ್ರೆ, ರಾಣೆಬೆನ್ನೂರು",
        "name_hi": "सरकारी पशु अस्पताल, राणेबेन्नूर",
        "type": "Taluk Veterinary Hospital",
        "district": "Haveri",
        "state": "Karnataka",
        "lat": 14.6231,
        "lon": 75.6214,
        "address": "Near KSRTC Bus Stand, Main Road, Ranebennur, Haveri 581115",
        "phone": "+91-8373-266512",
        "emergency_phone": "1962",
        "hours": "8:30 AM - 5:30 PM (Emergency on-call 24x7)",
        "doctor": "Dr. Savitha Patil, Veterinary Officer",
        "lsd_services": [
            "Field Vaccination Drives",
            "Antipyretic & Antibiotic Kits",
            "Fly Repellent & Disinfection Supplies"
        ],
        "bed_capacity": 15
    },
    {
        "id": "VET-HAV-03",
        "name": "1962 Mobile Veterinary Unit (MVU) - Haveri Rural Division",
        "name_kn": "1962 ಸಂಚಾರಿ ಪಶುವೈದ್ಯಕೀಯ ಘಟಕ (MVU) - ಹಾವೇರಿ ಗ್ರಾಮೀಣ",
        "name_hi": "1962 मोबाइल पशु चिकित्सा इकाई (MVU) - हावेरी",
        "type": "Mobile Veterinary Unit (1962)",
        "district": "Haveri",
        "state": "Karnataka",
        "lat": 14.7890,
        "lon": 75.3850,
        "address": "Dispatched to Doorstep across Haveri Taluk via Toll-Free 1962",
        "phone": "1962",
        "emergency_phone": "1962",
        "hours": "24x7 Dispatch to Farms",
        "doctor": "Mobile Critical Care Veterinary Squad",
        "lsd_services": [
            "Doorstep Emergency Cow Treatment",
            "Immediate Pyrexia Control",
            "On-spot Dermic Lesion Sterilization",
            "Quarantine Tagging"
        ],
        "bed_capacity": 0
    },

    # Dharwad / Hubballi
    {
        "id": "VET-DHW-01",
        "name": "Super Specialty Veterinary Hospital, Dharwad",
        "name_kn": "ಸೂಪರ್ ಸ್ಪೆಷಾಲಿಟಿ ಪಶು ಆಸ್ಪತ್ರೆ, ಧಾರವಾಡ",
        "name_hi": "सुपर स्पेशलिटी पशु अस्पताल, धारवाड़",
        "type": "Super Specialty Hospital",
        "district": "Dharwad / Hubballi",
        "state": "Karnataka",
        "lat": 15.4589,
        "lon": 75.0078,
        "address": "College Road, Near District Court, Dharwad 580001",
        "phone": "+91-836-2441088",
        "emergency_phone": "1962",
        "hours": "24x7 Emergency Services",
        "doctor": "Dr. R. K. Kulkarni, Chief Veterinary Officer",
        "lsd_services": [
            "Intensive Bovine Critical Care",
            "Skin Lesion Cryo-treatment & Dressing",
            "Neethling Strain Vaccine Depot",
            "ELISA & PCR Diagnostic Screening"
        ],
        "bed_capacity": 50
    },
    {
        "id": "VET-DHW-02",
        "name": "Veterinary Polyclinic & Hospital, Hubballi",
        "name_kn": "ಪಶು ಪಾಲಿಕ್ಲಿನಿಕ್ ಮತ್ತು ಆಸ್ಪತ್ರೆ, ಹುಬ್ಬಳ್ಳಿ",
        "name_hi": "पशु पॉलीक्लिनिक एवं अस्पताल, हुबली",
        "type": "District Polyclinic (24x7)",
        "district": "Dharwad / Hubballi",
        "state": "Karnataka",
        "lat": 15.3524,
        "lon": 75.1412,
        "address": "Club Road, Deshpande Nagar, Hubballi 580029",
        "phone": "+91-836-2350124",
        "emergency_phone": "1962",
        "hours": "24x7 Emergency Care",
        "doctor": "Dr. Anand Shettar, Veterinary Specialist",
        "lsd_services": [
            "LSD Isolation Unit",
            "Secondary Bacterial Infection Management",
            "Herd Ring Vaccination Dispatch"
        ],
        "bed_capacity": 30
    },

    # Bengaluru Urban
    {
        "id": "VET-BLR-01",
        "name": "KVAFSU Veterinary College Hospital, Hebbal",
        "name_kn": "ಪಶುವೈದ್ಯಕೀಯ ಕಾಲೇಜು ಆಸ್ಪತ್ರೆ (KVAFSU), ಹೆಬ್ಬಾಳ, ಬೆಂಗಳೂರು",
        "name_hi": "पशु चिकित्सा कॉलेज अस्पताल (KVAFSU), हेब्बाल, बेंगलुरु",
        "type": "Apex University Teaching Hospital (24x7)",
        "district": "Bengaluru Urban",
        "state": "Karnataka",
        "lat": 13.0315,
        "lon": 77.5898,
        "address": "KVAFSU Campus, Bellary Road, Hebbal, Bengaluru 560024",
        "phone": "+91-80-23411483",
        "emergency_phone": "1962",
        "hours": "24x7 Emergency Surgery & Medicine",
        "doctor": "Dr. B. Ramesh, Hospital Superintendent & Professor",
        "lsd_services": [
            "Advanced Virology Diagnostics & Sequencing",
            "24x7 Cattle Inpatient Quarantine Wards",
            "State Nodal LSD Reference Laboratory",
            "Full Supportive Therapy & Oxygenation"
        ],
        "bed_capacity": 80
    },
    {
        "id": "VET-BLR-02",
        "name": "Institute of Animal Health & Veterinary Biologicals (IAH&VB)",
        "name_kn": "ಪ್ರಾಣಿ ಆರೋಗ್ಯ ಮತ್ತು ಜೈವಿಕ ಸಂಸ್ಥೆ (IAH&VB), ಹೆಬ್ಬಾಳ",
        "name_hi": "पशु स्वास्थ्य एवं पशु चिकित्सा जैविक संस्थान (IAH&VB)",
        "type": "State Viral Diagnostic & Vaccine Center",
        "district": "Bengaluru Urban",
        "state": "Karnataka",
        "lat": 13.0340,
        "lon": 77.5912,
        "address": "IAH&VB Campus, PB No. 2440, Hebbal, Bengaluru 560024",
        "phone": "+91-80-23411502",
        "emergency_phone": "8277100200",
        "hours": "9:00 AM - 5:30 PM (Lab operates 24x7 during outbreaks)",
        "doctor": "Director of Animal Health & Biological Production",
        "lsd_services": [
            "RT-PCR Confirmatory Test for Capripoxvirus",
            "Homologous LSD Vaccine Production & Distribution",
            "Serum Neutralization & Antigen Assays"
        ],
        "bed_capacity": 0
    },
    {
        "id": "VET-BLR-03",
        "name": "Queen Victoria Veterinary Hospital, Queens Road",
        "name_kn": "ಕ್ವೀನ್ ವಿಕ್ಟೋರಿಯಾ ಪಶು ಆಸ್ಪತ್ರೆ, ಕ್ವೀನ್ಸ್ ರಸ್ತೆ, ಬೆಂಗಳೂರು",
        "name_hi": "क्वीन विक्टोरिया पशु अस्पताल, क्वींस रोड, बेंगलुरु",
        "type": "Government Multi-Specialty Hospital",
        "district": "Bengaluru Urban",
        "state": "Karnataka",
        "lat": 12.9845,
        "lon": 77.6010,
        "address": "No. 1 Queens Road, Shivaji Nagar, Bengaluru 560051",
        "phone": "+91-80-22861214",
        "emergency_phone": "1962",
        "hours": "24x7 Emergency Trauma & Care",
        "doctor": "Dr. Pradeep Kumar, Chief Veterinary Officer",
        "lsd_services": [
            "Immediate Lesion Dressing & Pain Relief",
            "Dairy Herd Prophylaxis",
            "Milk Quality & Fever Monitoring"
        ],
        "bed_capacity": 40
    },

    # Mysuru District
    {
        "id": "VET-MYS-01",
        "name": "District Veterinary Polyclinic & Hospital, Mysuru",
        "name_kn": "ಜಿಲ್ಲಾ ಪಶು ಪಾಲಿಕ್ಲಿನಿಕ್ ಮತ್ತು ಆಸ್ಪತ್ರೆ, ಮೈಸೂರು",
        "name_hi": "जिला पशु पॉलीक्लिनिक एवं अस्पताल, मैसूरु",
        "type": "District Polyclinic (24x7)",
        "district": "Mysuru",
        "state": "Karnataka",
        "lat": 12.3112,
        "lon": 76.6492,
        "address": "Near Sub-Urban Bus Stand, B.N. Road, Mysuru 570001",
        "phone": "+91-821-2443615",
        "emergency_phone": "1962",
        "hours": "24x7 Emergency Department",
        "doctor": "Dr. Nagaraj M., Deputy Director (Animal Health)",
        "lsd_services": [
            "Inpatient Bovine Isolation Ward",
            "Vaccination Protocol Dispatch (KMF Dairy Unions)",
            "Emergency Pyrexia Management"
        ],
        "bed_capacity": 45
    },

    # Belagavi District
    {
        "id": "VET-BEL-01",
        "name": "District Veterinary Polyclinic, Belagavi",
        "name_kn": "ಜಿಲ್ಲಾ ಪಶು ಪಾಲಿಕ್ಲಿನಿಕ್, ಬೆಳಗಾವಿ",
        "name_hi": "जिला पशु पॉलीक्लिनिक, बेलगावी",
        "type": "District Polyclinic (24x7)",
        "district": "Belagavi",
        "state": "Karnataka",
        "lat": 15.8562,
        "lon": 74.5124,
        "address": "Club Road, Camp, Belagavi 590001",
        "phone": "+91-831-2420455",
        "emergency_phone": "1962",
        "hours": "24x7 Emergency Inpatient",
        "doctor": "Dr. Santosh Mutalik, Senior Veterinary Officer",
        "lsd_services": [
            "Border Checkpost Screening & Quarantine",
            "Mass Cattle Ring Vaccination",
            "Vector Repellent Spray Units"
        ],
        "bed_capacity": 35
    },

    # Shivamogga District
    {
        "id": "VET-SHV-01",
        "name": "KVAFSU Veterinary College Hospital, Shivamogga",
        "name_kn": "ಪಶುವೈದ್ಯಕೀಯ ಕಾಲೇಜು ಆಸ್ಪತ್ರೆ (KVAFSU), ಶಿವಮೊಗ್ಗ",
        "name_hi": "पशु चिकित्सा कॉलेज अस्पताल, शिवमोगा",
        "type": "Apex University Teaching Hospital (24x7)",
        "district": "Shivamogga",
        "state": "Karnataka",
        "lat": 13.9850,
        "lon": 75.6420,
        "address": "Sogane, Post Box No. 19, Shivamogga 577204",
        "phone": "+91-8182-268800",
        "emergency_phone": "1962",
        "hours": "24x7 Inpatient & Emergency Referral",
        "doctor": "Prof. Dr. Vinay Kumar, Clinical Department Head",
        "lsd_services": [
            "High-Volume Critical Bovine Inpatient",
            "Advanced Virological PCR Detection",
            "Deep Tissue Nodule Care & Anti-Septic Protocols"
        ],
        "bed_capacity": 60
    },

    # Hassan District
    {
        "id": "VET-HAS-01",
        "name": "KVAFSU Veterinary College Hospital, Hassan",
        "name_kn": "ಪಶುವೈದ್ಯಕೀಯ ಕಾಲೇಜು ಆಸ್ಪತ್ರೆ (KVAFSU), ಹಾಸನ",
        "name_hi": "पशु चिकित्सा कॉलेज अस्पताल, हासन",
        "type": "Apex University Teaching Hospital (24x7)",
        "district": "Hassan",
        "state": "Karnataka",
        "lat": 13.0210,
        "lon": 76.1280,
        "address": "Kandali, Hassan 573217",
        "phone": "+91-8172-258010",
        "emergency_phone": "1962",
        "hours": "24x7 Veterinary Casualty & Wards",
        "doctor": "Dr. Chandrashekar B., Medical Superintendent",
        "lsd_services": [
            "24x7 Emergency Cattle Trauma & Fever Center",
            "LSD Quarantine Housing",
            "Neethling Strain Prophylaxis Supply"
        ],
        "bed_capacity": 55
    },

    # Tumakuru District
    {
        "id": "VET-TUM-01",
        "name": "Government District Veterinary Hospital, Tumakuru",
        "name_kn": "ಸರ್ಕಾರಿ ಜಿಲ್ಲಾ ಪಶು ಆಸ್ಪತ್ರೆ, ತುಮಕೂರು",
        "name_hi": "सरकारी जिला पशु अस्पताल, तुमकुरु",
        "type": "District Polyclinic (24x7)",
        "district": "Tumakuru",
        "state": "Karnataka",
        "lat": 13.3410,
        "lon": 77.1020,
        "address": "Near Town Hall, B.H. Road, Tumakuru 572101",
        "phone": "+91-816-2278450",
        "emergency_phone": "1962",
        "hours": "24x7 Emergency Care",
        "doctor": "Dr. Girish Babu, Assistant Director",
        "lsd_services": [
            "LSD Symptomatic Care & Antipyretic Supply",
            "Dairy Cooperative Ring Vaccination",
            "1962 Mobile Unit Base Station"
        ],
        "bed_capacity": 30
    },

    # Mandya District
    {
        "id": "VET-MAN-01",
        "name": "District Veterinary Hospital, Mandya",
        "name_kn": "ಜಿಲ್ಲಾ ಪಶು ಆಸ್ಪತ್ರೆ, ಮಂಡ್ಯ",
        "name_hi": "जिला पशु अस्पताल, मांड्या",
        "type": "District Veterinary Hospital",
        "district": "Mandya",
        "state": "Karnataka",
        "lat": 12.5290,
        "lon": 76.9010,
        "address": "Opposite DC Office, Bengaluru-Mysuru Highway, Mandya 571401",
        "phone": "+91-8232-224150",
        "emergency_phone": "1962",
        "hours": "8:00 AM - 6:00 PM (24x7 on-call)",
        "doctor": "Dr. Shivaraju M., Senior Veterinary Officer",
        "lsd_services": [
            "MANMUL Dairy Member Priority Clinic",
            "Goat Pox Vaccine Free Inoculation",
            "Local Fly / Vector Repellent Dispensation"
        ],
        "bed_capacity": 25
    },

    # Kalaburagi District (North Karnataka)
    {
        "id": "VET-KLB-01",
        "name": "District Veterinary Polyclinic, Kalaburagi",
        "name_kn": "ಜಿಲ್ಲಾ ಪಶು ಪಾಲಿಕ್ಲಿನಿಕ್, ಕಲಬುರಗಿ",
        "name_hi": "जिला पशु पॉलीक्लिनिक, कलबुर्गी",
        "type": "District Polyclinic (24x7)",
        "district": "Kalaburagi",
        "state": "Karnataka",
        "lat": 17.3380,
        "lon": 76.8410,
        "address": "Sedam Road, Near High Court Bench, Kalaburagi 585105",
        "phone": "+91-8472-221230",
        "emergency_phone": "1962",
        "hours": "24x7 Emergency Services",
        "doctor": "Dr. Basavaraj Biradar, Chief Veterinary Officer",
        "lsd_services": [
            "North Karnataka Regional LSD Diagnostic Desk",
            "Emergency Herd Treatment Teams",
            "Isolation & Biosecurity Advisory"
        ],
        "bed_capacity": 40
    },

    # National Reference Institutes
    {
        "id": "VET-NAT-01",
        "name": "ICAR - Indian Veterinary Research Institute (IVRI)",
        "name_kn": "ಐಸಿಎಆರ್ - ಭಾರತೀಯ ಪಶುವೈದ್ಯಕೀಯ ಸಂಶೋಧನಾ ಸಂಸ್ಥೆ (IVRI)",
        "name_hi": "भाकृअनुप - भारतीय पशु चिकित्सा अनुसंधान संस्थान (IVRI)",
        "type": "National Apex Research Institute (ICAR)",
        "district": "National HQ / New Delhi",
        "state": "Uttar Pradesh / All-India",
        "lat": 28.3750,
        "lon": 79.4310,
        "address": "IVRI Campus, Izatnagar, Bareilly, UP 243122",
        "phone": "+91-581-2300096",
        "emergency_phone": "1962",
        "hours": "24x7 National Emergency Disease Surveillance",
        "doctor": "National Viral Disease Surveillance Directorate",
        "lsd_services": [
            "National Reference Laboratory for Capripoxvirus",
            "Lumpi-ProVacInd Vaccine Technology Developer",
            "Genome Sequencing & Phylodynamics"
        ],
        "bed_capacity": 150
    },
    {
        "id": "VET-NAT-02",
        "name": "ICAR - National Dairy Research Institute (NDRI), Karnal",
        "name_kn": "ಐಸಿಎಆರ್ - ರಾಷ್ಟ್ರೀಯ ಡೈರಿ ಸಂಶೋಧನಾ ಸಂಸ್ಥೆ (NDRI)",
        "name_hi": "भाकृअनुप - राष्ट्रीय डेयरी अनुसंधान संस्थान (NDRI)",
        "type": "National Dairy Health Institute",
        "district": "National HQ / New Delhi",
        "state": "Haryana / All-India",
        "lat": 29.6912,
        "lon": 76.9930,
        "address": "NDRI Campus, Karnal, Haryana 132001",
        "phone": "+91-184-2259002",
        "emergency_phone": "1962",
        "hours": "24x7 Referral & Research",
        "doctor": "Head, Animal Health & Medicine Division",
        "lsd_services": [
            "Dairy Herd Lactation & Mastitis Post-LSD Care",
            "Standardized Biosecurity Protocols for Commercial Farms"
        ],
        "bed_capacity": 100
    }
]

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two GPS coordinates in kilometers."""
    R = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (math.sin(delta_phi / 2.0) ** 2 +
         math.cos(phi1) * math.cos(phi2) * (math.sin(delta_lambda / 2.0) ** 2))
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return round(R * c, 1)

def estimate_travel_time(distance_km: float, is_mobile: bool = False, lang: str = "en") -> str:
    """Estimates vehicle travel time assuming ~45 km/h rural/suburban cattle transit."""
    if is_mobile:
        if lang == "kn":
            return "ಮನೆಬಾಗಿಲಿಗೆ ರವಾನೆ (~25-40 ನಿಮಿಷಗಳು)"
        elif lang == "hi":
            return "द्वार पर प्रेषण (~25-40 मिनट)"
        return "Doorstep Dispatch (~25–40 mins response)"

    if distance_km <= 0.8:
        if lang == "kn":
            return "~2 ನಿಮಿಷಗಳ ಪ್ರಯಾಣ"
        elif lang == "hi":
            return "~2 मिनट की ड्राइव"
        return "~2 mins drive"

    mins = int(round(distance_km / 45.0 * 60))
    if mins < 60:
        if lang == "kn":
            return f"~{mins} ನಿಮಿಷಗಳ ಪ್ರಯಾಣ"
        elif lang == "hi":
            return f"~{mins} मिनट की ड्राइव"
        return f"~{mins} mins drive"

    hours = mins // 60
    rem_mins = mins % 60
    if rem_mins == 0:
        if lang == "kn":
            return f"~{hours} ಗಂಟೆ ಪ್ರಯಾಣ"
        elif lang == "hi":
            return f"~{hours} घंटे की ड्राइव"
        return f"~{hours} hr drive"

    if lang == "kn":
        return f"~{hours} ಗಂಟೆ {rem_mins} ನಿಮಿಷಗಳ ಪ್ರಯಾಣ"
    elif lang == "hi":
        return f"~{hours} घंटे {rem_mins} मिनट की ड्राइव"
    return f"~{hours} hr {rem_mins} mins drive"

def get_facility_status(hours_str: str) -> dict:
    """Calculates real-time open/closed status based on current time."""
    import datetime
    now = datetime.datetime.now()
    cur_hour = now.hour
    is_24x7 = "24x7" in hours_str

    if is_24x7:
        return {
            "is_open": True,
            "badge_en": "🟢 OPEN NOW (24x7 Emergency Inpatient)",
            "badge_kn": "🟢 ತೆರೆದಿದೆ (24x7 ತುರ್ತು ಸೇವೆ)",
            "badge_hi": "🟢 खुला है (24x7 आपातकालीन सेवा)",
            "badge_color": "#16A34A"
        }
    elif 8 <= cur_hour < 18:
        return {
            "is_open": True,
            "badge_en": "🟢 OPEN NOW (Closes at 6:00 PM)",
            "badge_kn": "🟢 ತೆರೆದಿದೆ (ಸಂಜೆ 6:00 ಕ್ಕೆ ಮುಕ್ತಾಯ)",
            "badge_hi": "🟢 खुला है (शाम 6:00 बजे बंद)",
            "badge_color": "#16A34A"
        }
    else:
        return {
            "is_open": False,
            "badge_en": "🔴 CLOSED NOW (Opens 8:00 AM • Call 1962 for Emergency)",
            "badge_kn": "🔴 ಮುಚ್ಚಲಾಗಿದೆ (ಬೆಳಿಗ್ಗೆ 8:00 ಕ್ಕೆ ಆರಂಭ • ತುರ್ತಿಗೆ 1962 ಗೆ ಕರೆ ಮಾಡಿ)",
            "badge_hi": "🔴 बंद है (सुबह 8:00 बजे खुलेगा • आपातकाल हेतु 1962 डायल करें)",
            "badge_color": "#DC2626"
        }

def get_all_districts():
    """Returns sorted list of all available districts."""
    return list(DISTRICT_COORDINATES.keys())

def find_nearest_hospitals(selected_district="Haveri", facility_filter="All Facilities", max_radius_km=None, sort_by="distance", max_results=30):
    """
    Finds, enriches and ranks veterinary hospitals based on proximity to selected district center.
    Supports radius filtering, travel time, real-time open status, and sorting.
    """
    ref_lat, ref_lon = DISTRICT_COORDINATES.get(selected_district, DISTRICT_COORDINATES["Haveri"])

    results = []
    for h in VET_HOSPITALS_DB:
        # Filter check
        if facility_filter != "All Facilities":
            if facility_filter not in h["type"]:
                continue

        dist_km = haversine_distance(ref_lat, ref_lon, h["lat"], h["lon"])

        # Radius filter
        if max_radius_km is not None and dist_km > max_radius_km:
            continue

        is_mobile = "Mobile" in h["type"]
        is_24x7 = "24x7" in h["type"] or "24x7" in h["hours"]

        h_copy = dict(h)
        h_copy["distance_km"] = dist_km
        h_copy["is_mobile"] = is_mobile
        h_copy["is_emergency_24x7"] = is_24x7
        h_copy["travel_time_en"] = estimate_travel_time(dist_km, is_mobile=is_mobile, lang="en")
        h_copy["travel_time_kn"] = estimate_travel_time(dist_km, is_mobile=is_mobile, lang="kn")
        h_copy["travel_time_hi"] = estimate_travel_time(dist_km, is_mobile=is_mobile, lang="hi")

        status_info = get_facility_status(h["hours"])
        h_copy["status"] = status_info

        # Clean phone for tel: links
        clean_p = "".join(c for c in h["phone"] if c.isdigit() or c == "+")
        h_copy["clean_phone"] = clean_p
        h_copy["tel_url"] = f"tel:{clean_p}"
        h_copy["tel_emergency_url"] = f"tel:{''.join(c for c in h['emergency_phone'] if c.isdigit() or c == '+')}"

        # Dual Navigation URLs
        h_copy["gmaps_directions_url"] = f"https://www.google.com/maps/dir/?api=1&destination={h['lat']},{h['lon']}"
        h_copy["gmaps_view_url"] = f"https://www.google.com/maps/search/?api=1&query={h['lat']},{h['lon']}"
        h_copy["gmaps_url"] = h_copy["gmaps_directions_url"]

        results.append(h_copy)

    # Sorting
    if sort_by == "emergency":
        results.sort(key=lambda x: (not x["is_emergency_24x7"], x["distance_km"]))
    elif sort_by == "beds":
        results.sort(key=lambda x: (-x.get("bed_capacity", 0), x["distance_km"]))
    elif sort_by == "name":
        results.sort(key=lambda x: x["name"])
    else:  # default: nearest first
        results.sort(key=lambda x: x["distance_km"])

    return results[:max_results]

def get_hospitals_dataframe(hospitals_list):
    """
    Converts hospitals list to a pandas DataFrame formatted for st.map and display.
    """
    if not hospitals_list:
        return pd.DataFrame()

    df = pd.DataFrame(hospitals_list)
    return df
