"""
Sample clinical discharge summaries for the hackathon demo.

In production these come from an OpenSearch EHR index. Here they live in memory
so the demo runs without any infrastructure.
"""

SAMPLE_PATIENTS = {
    "P001": {
        "name": "James Thornton",
        "dob": "1952-08-21",
        "mrn": "P001",
        "admission_date": "2025-03-04",
        "discharge_date": "2025-03-11",
        "ward": "Cardiology",
    },
    "P002": {
        "name": "Margaret Osei",
        "dob": "1961-11-03",
        "mrn": "P002",
        "admission_date": "2025-03-06",
        "discharge_date": "2025-03-14",
        "ward": "Respiratory",
    },
    "P003": {
        "name": "Robert Kinnaird",
        "dob": "1945-05-17",
        "mrn": "P003",
        "admission_date": "2025-03-10",
        "discharge_date": "2025-03-19",
        "ward": "Orthopaedics",
    },
}

# Realistic (fictional) discharge summaries
SAMPLE_DOCUMENTS = {
    "P001": {
        "doc_id": "DS-P001",
        "patient_id": "P001",
        "document_type": "discharge_summary",
        "text": """
DISCHARGE SUMMARY

Patient: James Thornton  DOB: 21/08/1952  MRN: P001
Admission: 04/03/2025  Discharge: 11/03/2025
Consultant: Dr A. Mehta, Cardiology

PRESENTING COMPLAINT
Acute onset central chest pain radiating to left arm, associated with diaphoresis and nausea.
Onset 2 hours prior to arrival.

HISTORY OF PRESENTING COMPLAINT
72-year-old male with known hypertension and type 2 diabetes mellitus. Presented via
ambulance with typical features of acute coronary syndrome. ECG on arrival showed
ST-elevation in leads II, III and aVF consistent with an inferior STEMI.

INVESTIGATIONS
- Troponin I: 4,820 ng/L (raised)
- ECG: Inferior ST-elevation
- Echo: Inferior wall hypokinesis, EF 45%
- Bloods: HbA1c 68 mmol/mol, eGFR 58 mL/min

TREATMENT
Patient taken to catheter laboratory. Coronary angiography revealed occlusion of the
right coronary artery. Successful percutaneous coronary intervention with drug-eluting
stent insertion to the RCA. Door-to-balloon time 47 minutes.
Post-procedure course uncomplicated. No contrast-induced nephropathy.

BACKGROUND CONDITIONS
- Hypertension (well controlled on amlodipine and ramipril)
- Type 2 diabetes mellitus (metformin, held peri-procedure)
- Hypercholesterolaemia

DISCHARGE MEDICATIONS
- Aspirin 75mg OD (lifelong)
- Ticagrelor 90mg BD (12 months)
- Ramipril 5mg OD
- Atorvastatin 80mg OD
- Bisoprolol 5mg OD
- Metformin 1g BD (restarted)

FOLLOW UP
Cardiology clinic 6 weeks. Cardiac rehabilitation referral made.

PRIMARY DIAGNOSIS: Inferior ST-elevation myocardial infarction (STEMI)
""",
    },
    "P002": {
        "doc_id": "DS-P002",
        "patient_id": "P002",
        "document_type": "discharge_summary",
        "text": """
DISCHARGE SUMMARY

Patient: Margaret Osei  DOB: 03/11/1961  MRN: P002
Admission: 06/03/2025  Discharge: 14/03/2025
Consultant: Dr S. Rashid, Respiratory Medicine

PRESENTING COMPLAINT
Worsening breathlessness and productive cough for 5 days, with green sputum and fever.

HISTORY OF PRESENTING COMPLAINT
63-year-old female with a 35 pack-year smoking history and known COPD (GOLD stage III).
Presented with an acute exacerbation of COPD triggered by a viral upper respiratory
tract infection. On arrival: RR 28, SpO2 86% on air, temperature 38.2°C.
ABG: pH 7.31, pCO2 7.1 kPa, pO2 7.8 kPa — type 2 respiratory failure.

INVESTIGATIONS
- CXR: Hyperinflated lung fields, no consolidation, no pneumothorax
- CT-PA: No pulmonary embolism
- Sputum culture: Haemophilus influenzae (sensitive to co-amoxiclav)
- Blood cultures: No growth

TREATMENT
Initiated non-invasive ventilation (BiPAP) for 36 hours with good response.
IV co-amoxiclav 1.2g TDS converted to oral after 48 hours.
Nebulised salbutamol and ipratropium QDS. Prednisolone 40mg OD for 5 days.
Weaned off NIV successfully. Smoking cessation advice given.

BACKGROUND CONDITIONS
- COPD (GOLD stage III) — on tiotropium, LABA/ICS
- Obesity (BMI 34)
- Hypertension

DISCHARGE MEDICATIONS
- Co-amoxiclav 625mg TDS (5-day course to complete)
- Prednisolone 30mg OD (3 further days, then stop)
- Tiotropium inhaler OD (continued)
- Salbutamol inhaler PRN
- Amlodipine 10mg OD

FOLLOW UP
Respiratory outpatients 6 weeks. Spirometry to be repeated. Smoking cessation clinic.

PRIMARY DIAGNOSIS: Acute exacerbation of COPD with type 2 respiratory failure
""",
    },
    "P003": {
        "doc_id": "DS-P003",
        "patient_id": "P003",
        "document_type": "discharge_summary",
        "text": """
DISCHARGE SUMMARY

Patient: Robert Kinnaird  DOB: 17/05/1945  MRN: P003
Admission: 10/03/2025  Discharge: 19/03/2025
Consultant: Mr G. Patel, Orthopaedic Surgery

PRESENTING COMPLAINT
Fall at home with immediate inability to weight-bear on left leg.

HISTORY OF PRESENTING COMPLAINT
79-year-old male presenting following a mechanical fall at home. Found on floor by carer.
X-ray confirmed displaced intracapsular fracture of the left neck of femur.
Past history significant for osteoporosis (on alendronate) and mild cognitive impairment.
Pre-operative assessment showed AF (known, on apixaban), eGFR 42 mL/min.
Apixaban withheld 48 hours pre-operatively.

INVESTIGATIONS
- X-ray hip: Displaced intracapsular neck of femur fracture (Garden IV)
- Pre-op bloods: Hb 108 g/L, eGFR 42, INR 1.1
- ECG: Atrial fibrillation, rate 78 bpm

TREATMENT
Patient underwent cemented total hip replacement under spinal anaesthesia on day 2
of admission (within 36 hours of admission as per NICE guidelines).
Post-operative course complicated by a 2-unit blood transfusion for symptomatic
post-operative anaemia (Hb nadir 72 g/L).
DVT prophylaxis: LMWH peri-operatively, apixaban restarted day 5 post-op.
Physiotherapy and occupational therapy input throughout admission.
Discharged to community rehabilitation.

BACKGROUND CONDITIONS
- Osteoporosis
- Atrial fibrillation (rate-controlled, anticoagulated)
- Mild cognitive impairment
- Chronic kidney disease stage 3b

DISCHARGE MEDICATIONS
- Apixaban 2.5mg BD (continued)
- Bisoprolol 2.5mg OD
- Alendronic acid 70mg weekly
- Calcium + Vitamin D supplementation
- Paracetamol 1g QDS (pain)

FOLLOW UP
Orthopaedic clinic 6 weeks. Bone health clinic referral. Falls assessment.

PRIMARY DIAGNOSIS: Left displaced intracapsular fracture of neck of femur
PROCEDURE: Left cemented total hip replacement
""",
    },
}
