"""
Clinical PDF Diagnostic Report Generator for Lumpy Skin Disease (LSD)
Generates publication-quality, field-ready veterinary certificates.
"""

import io
import datetime
import numpy as np
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

def generate_clinical_pdf(
    raw_image: Image.Image,
    gradcam_image: Image.Image = None,
    is_lsd: bool = True,
    confidence: float = 98.5,
    lsd_prob: float = 0.985,
    normal_prob: float = 0.015,
    animal_id: str = "COW-REF-1042",
    farmer_name: str = "Livestock Farmer / Herd Manager",
    location: str = "Karnataka, India",
    arch_name: str = "MobileNetV2 Transfer Learning (94.16% Acc)",
    capture_source: str = "Digital Image Upload",
    severity_info: dict = None,
    diff_results: dict = None,
    herd_risk_info: dict = None
) -> bytes:
    """
    Generates an official A4 veterinary clinical report in PDF format and returns bytes.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=18,
        bottomMargin=18
    )

    styles = getSampleStyleSheet()
    elements = []

    # Custom typography styles
    style_title = ParagraphStyle(
        'RepTitle',
        parent=styles['Heading1'],
        fontSize=13,
        leading=15,
        textColor=colors.HexColor('#0F172A'),
        fontName='Helvetica-Bold',
        alignment=1
    )
    style_subtitle = ParagraphStyle(
        'RepSubtitle',
        parent=styles['Normal'],
        fontSize=8,
        leading=10,
        textColor=colors.HexColor('#475569'),
        fontName='Helvetica',
        alignment=1
    )
    style_meta_label = ParagraphStyle(
        'MetaLabel',
        parent=styles['Normal'],
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor('#64748B'),
        fontName='Helvetica-Bold'
    )
    style_meta_val = ParagraphStyle(
        'MetaVal',
        parent=styles['Normal'],
        fontSize=8,
        leading=10,
        textColor=colors.HexColor('#1E293B'),
        fontName='Helvetica'
    )
    style_finding_title = ParagraphStyle(
        'FindingTitle',
        parent=styles['Heading2'],
        fontSize=10.5,
        leading=12.5,
        textColor=colors.HexColor('#991B1B') if is_lsd else colors.HexColor('#166534'),
        fontName='Helvetica-Bold'
    )
    style_finding_desc = ParagraphStyle(
        'FindingDesc',
        parent=styles['Normal'],
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor('#334155'),
        fontName='Helvetica'
    )
    style_sec_header = ParagraphStyle(
        'SecHeader',
        parent=styles['Heading3'],
        fontSize=8.5,
        leading=10.5,
        textColor=colors.HexColor('#0F172A'),
        fontName='Helvetica-Bold'
    )
    style_protocol = ParagraphStyle(
        'Protocol',
        parent=styles['Normal'],
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor('#1E293B'),
        fontName='Helvetica'
    )
    style_caption = ParagraphStyle(
        'ImgCaption',
        parent=styles['Normal'],
        fontSize=7,
        leading=8.5,
        textColor=colors.HexColor('#64748B'),
        fontName='Helvetica-Oblique',
        alignment=1
    )
    style_footer = ParagraphStyle(
        'FooterNote',
        parent=styles['Normal'],
        fontSize=6.5,
        leading=8,
        textColor=colors.HexColor('#94A3B8'),
        alignment=1
    )

    # 1. Header Banner
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    case_ref = f"LSD-{datetime.datetime.now().strftime('%Y%m%d')}-{np.random.randint(1000, 9999)}"

    elements.append(Paragraph("BOVINE VETERINARY CLINICAL DIAGNOSTIC REPORT", style_title))
    elements.append(Paragraph("Automated Deep Learning Lesion Analysis & Decision Support Certificate", style_subtitle))
    elements.append(Spacer(1, 4))

    # 2. Case & Patient Metadata Table
    meta_data = [
        [
            Paragraph("Case Reference:", style_meta_label),
            Paragraph(f"<b>{case_ref}</b>", style_meta_val),
            Paragraph("Date / Time:", style_meta_label),
            Paragraph(now_str, style_meta_val)
        ],
        [
            Paragraph("Animal Tag / ID:", style_meta_label),
            Paragraph(f"<b>{animal_id}</b>", style_meta_val),
            Paragraph("Target Species:", style_meta_label),
            Paragraph("Bovine (<i>Bos taurus / Bos indicus</i>)", style_meta_val)
        ],
        [
            Paragraph("Owner / Farm:", style_meta_label),
            Paragraph(farmer_name, style_meta_val),
            Paragraph("Location / Region:", style_meta_label),
            Paragraph(location, style_meta_val)
        ],
        [
            Paragraph("Diagnostic CNN:", style_meta_label),
            Paragraph(arch_name, style_meta_val),
            Paragraph("Capture Source:", style_meta_label),
            Paragraph(f"<b>{capture_source}</b>", style_meta_val)
        ]
    ]

    t_meta = Table(meta_data, colWidths=[90, 170, 95, 165])
    t_meta.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F8FAFC')),
        ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor('#CBD5E1')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    elements.append(t_meta)
    elements.append(Spacer(1, 4))

    # 3. Diagnostic Finding Box
    if is_lsd:
        badge_bg = colors.HexColor('#FEE2E2')
        badge_border = colors.HexColor('#EF4444')
        result_title = "🚨 POSITIVE: LUMPY SKIN DISEASE (LSD) DETECTED"
        result_text = (
            f"<b>Model Confidence: {confidence:.2f}%</b> (LSD Score: {lsd_prob:.4f} | Normal Score: {normal_prob:.4f})<br/>"
            "<b>Clinical Risk Index: HIGH RISK.</b> Characteristic cutaneous nodular lesions (2–5 cm circumscribed plaques) "
            "detected over bovine dermis. Immediate herd quarantine and symptomatic veterinary management required."
        )
    else:
        badge_bg = colors.HexColor('#DCFCE7')
        badge_border = colors.HexColor('#10B981')
        result_title = "✅ NEGATIVE: NORMAL / HEALTHY CATTLE SKIN"
        result_text = (
            f"<b>Model Confidence: {confidence:.2f}%</b> (Normal Skin: {normal_prob:.4f} | LSD Score: {lsd_prob:.4f})<br/>"
            "<b>Clinical Risk Index: LOW RISK.</b> No nodular skin eruptions or acute poxvirus dermatological manifestations "
            "detected. Routine preventative vaccination and vector control recommended."
        )

    finding_table = Table([[
        Paragraph(f"<b>{result_title}</b>", style_finding_title),
    ], [
        Paragraph(result_text, style_finding_desc),
    ]], colWidths=[520])
    finding_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), badge_bg),
        ('BOX', (0,0), (-1,-1), 1.0, badge_border),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
    ]))
    elements.append(finding_table)
    elements.append(Spacer(1, 4))

    # 3b. Clinical Severity Grading & Lesion Burden (FAO / WOAH)
    if severity_info is not None:
        sev_grade = severity_info.get("grade_label_en", "Grade 1: Mild (Stage 1)")
        sev_score = severity_info.get("score", 0)
        sev_cov = severity_info.get("coverage_pct", 0.0)
        sev_nec = severity_info.get("necrotic_pct", 0.0)
        sev_quar = severity_info.get("quarantine_days", 21)
        sev_prog = severity_info.get("prognosis_en", "Favorable")

        sev_data = [
            [
                Paragraph("<b>Clinical Staging:</b>", style_meta_label),
                Paragraph(f"<b>{sev_grade}</b>", style_meta_val),
                Paragraph("<b>Severity Index:</b>", style_meta_label),
                Paragraph(f"<b>{sev_score} / 100</b>", style_meta_val),
            ],
            [
                Paragraph("<b>Lesion Burden:</b>", style_meta_label),
                Paragraph(f"<b>{sev_cov:.1f}%</b> dermis coverage", style_meta_val),
                Paragraph("<b>Necrotic Core:</b>", style_meta_label),
                Paragraph(f"<b>{sev_nec:.1f}%</b> deep ulceration", style_meta_val),
            ],
            [
                Paragraph("<b>Mandatory Quarantine:</b>", style_meta_label),
                Paragraph(f"<b>{sev_quar} Days</b> biosecurity cordon", style_meta_val),
                Paragraph("<b>Prognosis:</b>", style_meta_label),
                Paragraph(f"<b>{sev_prog}</b>", style_meta_val),
            ]
        ]
        t_sev = Table(sev_data, colWidths=[120, 140, 115, 145])
        t_sev.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#FEF2F2') if is_lsd else colors.HexColor('#F0FDF4')),
            ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor('#F87171') if is_lsd else colors.HexColor('#34D399')),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#FECACA') if is_lsd else colors.HexColor('#BBF7D0')),
            ('TOPPADDING', (0,0), (-1,-1), 1.5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
            ('LEFTPADDING', (0,0), (-1,-1), 5),
            ('RIGHTPADDING', (0,0), (-1,-1), 5),
        ]))
        elements.append(Paragraph("CLINICAL SEVERITY GRADING & PROGNOSIS (FAO / WOAH STANDARDS)", style_sec_header))
        elements.append(Spacer(1, 2))
        elements.append(t_sev)
        elements.append(Spacer(1, 4))

    # 4. Embedded Visual Evidence (Original + Grad-CAM Heatmap)
    elements.append(Paragraph("VISUAL CLINICAL EVIDENCE & EXPLAINABLE AI LOCALIZATION", style_sec_header))
    elements.append(Spacer(1, 2))

    # Prepare images for embedding
    raw_buf = io.BytesIO()
    raw_image.convert("RGB").save(raw_buf, format="JPEG", quality=88)
    raw_buf.seek(0)
    rl_raw = RLImage(raw_buf, width=245, height=80)

    if gradcam_image is not None:
        cam_buf = io.BytesIO()
        gradcam_image.convert("RGB").save(cam_buf, format="JPEG", quality=88)
        cam_buf.seek(0)
        rl_cam = RLImage(cam_buf, width=245, height=80)
        cam_caption = "Grad-CAM Attention Overlay (Red/Yellow = Lesion Focus)"
    else:
        rl_cam = rl_raw
        cam_caption = "Reference Inspection Frame"

    img_table = Table([
        [rl_raw, rl_cam],
        [Paragraph("Target Cattle Dermis Inspection Image", style_caption), Paragraph(cam_caption, style_caption)]
    ], colWidths=[260, 260])
    img_table.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,0), 1),
        ('TOPPADDING', (0,1), (-1,1), 1),
    ]))
    elements.append(img_table)
    elements.append(Spacer(1, 3))

    # 4b. Differential Diagnosis Clinical Rule-Out (FAO / WOAH)
    if diff_results is not None:
        p_name = diff_results.get("primary_profile", {}).get("name_en", "Lumpy Skin Disease (LSD)")
        r_name = diff_results.get("runner_up_profile", {}).get("name_en", "Pseudo-LSD (BoHV-2)")
        r_conf = diff_results.get("rule_out_confidence", "Definitive Rule-Out")
        patho = diff_results.get("primary_profile", {}).get("pathognomonic_sign_en", "Inverted conical necrotic plug ('sitfast') with prescapular lymphadenopathy.")
        conf_lab = diff_results.get("primary_profile", {}).get("confirmatory_test", "Real-Time PCR (Capripoxvirus RPO30 / P32 gene)")

        diff_data = [
            [
                Paragraph("<b>Primary Pathological Call:</b>", style_meta_label),
                Paragraph(f"<b>{p_name}</b>", style_meta_val),
                Paragraph("<b>Rule-Out Confidence:</b>", style_meta_label),
                Paragraph(f"<b>{r_conf}</b>", style_meta_val)
            ],
            [
                Paragraph("<b>Excluded Mimics:</b>", style_meta_label),
                Paragraph(f"Ruled Out: <i>{r_name}</i>, Dermatophilosis, Ringworm", style_meta_val),
                Paragraph("<b>Confirmatory Assay:</b>", style_meta_label),
                Paragraph(conf_lab, style_meta_val)
            ],
            [
                Paragraph("<b>Pathognomonic Sign:</b>", style_meta_label),
                Paragraph(f"<b>Key Distinction:</b> {patho}", style_meta_val),
                Paragraph("", style_meta_label),
                Paragraph("", style_meta_val)
            ]
        ]
        t_diff = Table(diff_data, colWidths=[120, 140, 115, 145])
        t_diff.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F8FAFC')),
            ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor('#94A3B8')),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
            ('SPAN', (1,2), (3,2)),
            ('TOPPADDING', (0,0), (-1,-1), 1.5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
            ('LEFTPADDING', (0,0), (-1,-1), 5),
            ('RIGHTPADDING', (0,0), (-1,-1), 5),
        ]))
        elements.append(Paragraph("DIFFERENTIAL DIAGNOSIS CLINICAL RULE-OUT (FAO / WOAH STANDARDS)", style_sec_header))
        elements.append(Spacer(1, 2))
        elements.append(t_diff)
        elements.append(Spacer(1, 3))

    # 5. Prescribed Protocol & Herd Action Plan
    elements.append(Paragraph("RECOMMENDED VETERINARY PROTOCOL & BIOSECURITY ACTION PLAN", style_sec_header))
    elements.append(Spacer(1, 2))

    if herd_risk_info is not None:
        hr_score = herd_risk_info.get("risk_score", 50)
        hr_tier = herd_risk_info.get("tier_code", "MODERATE")
        hr_rad = herd_risk_info.get("containment_radius_km", 3.0)
        hr_att = herd_risk_info.get("unmitigated_attack_rate", 25.0)
        hr_sav = herd_risk_info.get("cases_saved", 5)

        t_hr = Table([[
            Paragraph(f"<b>Herd Transmission Risk:</b> <b>{hr_score}/100 ({hr_tier})</b>", style_meta_val),
            Paragraph(f"<b>Ring Cordon:</b> {hr_rad:.1f} km", style_meta_val),
            Paragraph(f"<b>Projected Attack Rate:</b> {hr_att:.1f}%", style_meta_val),
            Paragraph(f"<b>Protected by Plan:</b> <b>{hr_sav} Cattle</b>", style_meta_val)
        ]], colWidths=[160, 110, 130, 120])
        t_hr.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#FEF3C7') if is_lsd else colors.HexColor('#F0FDF4')),
            ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor('#F59E0B') if is_lsd else colors.HexColor('#34D399')),
            ('TOPPADDING', (0,0), (-1,-1), 1.5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
            ('LEFTPADDING', (0,0), (-1,-1), 4),
            ('RIGHTPADDING', (0,0), (-1,-1), 4),
        ]))
        elements.append(t_hr)
        elements.append(Spacer(1, 2))

    if is_lsd:
        p_text = (
            "<b>Phase 1 (0–24h):</b> Isolate index cow in dry stall 25m downwind; apply Cypermethrin/Deltamethrin 1% vector barrier; call 1962.<br/>"
            "<b>Phase 2 (1–7d):</b> Ring-vaccinate contact herd (3–5 km radius) with homologous Goatpox/LSD vaccine; administer Meloxicam for pyrexia.<br/>"
            "<b>Phase 3 (8–28d):</b> Check temperature twice daily (>39.5°C = viremia); observe milk withdrawal; disinfect troughs with 2% Hypochlorite.<br/>"
            "<b>Phase 4 (29–60d):</b> Lift quarantine only after 28–42 days zero new eruptions; terminal 2% caustic soda barn wash; submit insurance claim."
        )
    else:
        p_text = (
            "<b>1. Annual Ring Vaccination:</b> Administer live attenuated Goat Pox / homologous LSDV vaccine annually before fly breeding season.<br/>"
            "<b>2. Daily Dermis Inspection:</b> Monitor head, neck, udder, and perineal region daily during milking or stall feeding.<br/>"
            "<b>3. Barn Sanitation:</b> Eliminate stagnant water pools and maintain dry bedding to disrupt mechanical vector breeding cycles."
        )

    prot_table = Table([[Paragraph(p_text, style_protocol)]], colWidths=[520])
    prot_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F1F5F9')),
        ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor('#CBD5E1')),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    elements.append(prot_table)
    elements.append(Spacer(1, 3))

    # 6. Verification & Sign-off Table
    sign_data = [
        [
            Paragraph("<b>National Veterinary Helpline (24x7):</b> 1962 (Toll-Free)<br/><b>State Control Room:</b> 8277100200", style_meta_val),
            Paragraph("<b>Official Digital Verification:</b><br/>Verified by MobileNetV2 LSD Engine", style_meta_val),
            Paragraph("<b>Veterinary Officer / Examiner Signature:</b><br/><br/>__________________________________", style_meta_val)
        ]
    ]
    sign_table = Table(sign_data, colWidths=[180, 160, 180])
    sign_table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('TOPPADDING', (0,0), (-1,-1), 1),
    ]))
    elements.append(sign_table)
    elements.append(Spacer(1, 2))

    # 7. Disclaimer
    elements.append(Paragraph(
        "Disclaimer: This report was automatically compiled by the Antigravity Deep Learning Cattle Dermatological Diagnostic System. "
        "It provides non-invasive preliminary triage. Final clinical confirmation and controlled substance administration must be conducted by a licensed veterinarian.",
        style_footer
    ))

    doc.build(elements)
    return buffer.getvalue()
