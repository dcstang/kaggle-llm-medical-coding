"""
Simulated MedCAT tools for the hackathon demo.

In production, these tools call a Clinical API microservice that wraps a
real MedCAT model (loaded from a UMLS-licensed model pack).  MedCAT performs
transformer-based Named Entity Recognition and Linking (NER+L) against the
full SNOMED CT concept graph, then the official SNOMED CT Reference Sets are
used to deterministically map each SNOMED CUI to ICD-10 and OPCS-4 codes.

This demo replaces the MedCAT model with keyword pattern matching and
hardcoded lookup tables so the pipeline runs without any local model files.
The agent structure, tool signatures, and output schemas are identical to
production — only the inference engine is swapped out.

Production flow (for reference):
    Clinical text
        │
        ▼
    MedCAT NER+L  (transformer model, SNOMED CT concept graph)
        │  SNOMED CUIs + confidence scores
        ▼
    SNOMED CT → ICD-10 Reference Set  (deterministic lookup)
    SNOMED CT → OPCS-4 Reference Set  (deterministic lookup)
        │
        ▼
    Coded result with full CUI provenance
"""

import json
import re
from typing import Optional


# ---------------------------------------------------------------------------
# SNOMED CT concept registry (realistic CUIs for the three sample patients)
# ---------------------------------------------------------------------------

# Each entry: term_patterns → {cui, preferred_term, entity_type}
# entity_type: "finding" (→ ICD-10) or "procedure" (→ OPCS-4)
_CONCEPT_PATTERNS: list[dict] = [
    # --- Cardiology (P001: James Thornton) ---
    {
        "patterns": [r"inferior\s+stemi", r"inferior.*myocardial infarction", r"st.elevation.*inferior"],
        "cui": "57054005",
        "preferred_term": "Acute inferior myocardial infarction",
        "entity_type": "finding",
    },
    {
        "patterns": [r"stemi", r"st.elevation.*infarct"],
        "cui": "401303003",
        "preferred_term": "Acute ST segment elevation myocardial infarction",
        "entity_type": "finding",
    },
    {
        "patterns": [r"percutaneous coronary intervention", r"\bpci\b", r"coronary angioplasty"],
        "cui": "415070008",
        "preferred_term": "Percutaneous coronary intervention",
        "entity_type": "procedure",
    },
    {
        "patterns": [r"drug.eluting stent", r"des implant"],
        "cui": "415070008",   # mapped under same CUI for simplicity
        "preferred_term": "Insertion of drug-eluting coronary stent",
        "entity_type": "procedure",
    },
    {
        "patterns": [r"cardiogenic shock"],
        "cui": "30145004",
        "preferred_term": "Cardiogenic shock",
        "entity_type": "finding",
    },
    {
        "patterns": [r"left ventricular dysfunction", r"lv dysfunction", r"reduced ejection fraction", r"lvef"],
        "cui": "85232009",
        "preferred_term": "Left ventricular dysfunction",
        "entity_type": "finding",
    },
    {
        "patterns": [r"dual antiplatelet", r"dapt"],
        "cui": "229070002",
        "preferred_term": "Antiplatelet therapy",
        "entity_type": "procedure",
    },
    {
        "patterns": [r"type 2 diabetes", r"t2dm", r"type ii diabetes"],
        "cui": "44054006",
        "preferred_term": "Diabetes mellitus type 2",
        "entity_type": "finding",
    },
    {
        "patterns": [r"hypertension"],
        "cui": "38341003",
        "preferred_term": "Hypertensive disorder",
        "entity_type": "finding",
    },
    {
        "patterns": [r"hypercholesterolaemia", r"hypercholesterolemia", r"high cholesterol"],
        "cui": "13644009",
        "preferred_term": "Hypercholesterolaemia",
        "entity_type": "finding",
    },
    # --- Respiratory (P002: Margaret Osei) ---
    {
        "patterns": [r"acute exacerbation.*copd", r"copd.*exacerbat", r"aecopd"],
        "cui": "195951007",
        "preferred_term": "Acute exacerbation of chronic obstructive airways disease",
        "entity_type": "finding",
    },
    {
        "patterns": [r"\bcopd\b", r"chronic obstructive pulmonary", r"chronic obstructive airways"],
        "cui": "13645005",
        "preferred_term": "Chronic obstructive lung disease",
        "entity_type": "finding",
    },
    {
        "patterns": [r"type 2 respiratory failure", r"type ii respiratory failure", r"hypercapnic respiratory failure"],
        "cui": "65710008",
        "preferred_term": "Respiratory failure",
        "entity_type": "finding",
    },
    {
        "patterns": [r"non.invasive ventilation", r"\bniv\b", r"bipap"],
        "cui": "428311008",
        "preferred_term": "Non-invasive ventilation",
        "entity_type": "procedure",
    },
    {
        "patterns": [r"bronchospasm"],
        "cui": "4473006",
        "preferred_term": "Bronchospasm",
        "entity_type": "finding",
    },
    {
        "patterns": [r"pulmonary hypertension"],
        "cui": "70995007",
        "preferred_term": "Pulmonary hypertension",
        "entity_type": "finding",
    },
    {
        "patterns": [r"nebulised salbutamol", r"salbutamol nebuliser", r"salbutamol"],
        "cui": "372897005",
        "preferred_term": "Salbutamol nebulisation",
        "entity_type": "procedure",
    },
    {
        "patterns": [r"arterial blood gas", r"\babg\b"],
        "cui": "91554004",
        "preferred_term": "Arterial blood gas measurement",
        "entity_type": "procedure",
    },
    # --- Orthopaedics (P003: Robert Kinnaird) ---
    {
        "patterns": [r"neck of femur fracture", r"nof fracture", r"hip fracture", r"femoral neck fracture"],
        "cui": "73562006",
        "preferred_term": "Fracture of neck of femur",
        "entity_type": "finding",
    },
    {
        "patterns": [r"total hip replacement", r"\bthr\b", r"total hip arthroplasty", r"hip arthroplasty"],
        "cui": "52734007",
        "preferred_term": "Total replacement of hip joint",
        "entity_type": "procedure",
    },
    {
        "patterns": [r"cemented.*prosthesis", r"cemented.*implant", r"cemented hip"],
        "cui": "179305001",
        "preferred_term": "Primary cemented total hip replacement",
        "entity_type": "procedure",
    },
    {
        "patterns": [r"osteoporosis"],
        "cui": "64859006",
        "preferred_term": "Osteoporosis",
        "entity_type": "finding",
    },
    {
        "patterns": [r"delirium"],
        "cui": "2776000",
        "preferred_term": "Delirium",
        "entity_type": "finding",
    },
    {
        "patterns": [r"urinary tract infection", r"\buti\b"],
        "cui": "68566005",
        "preferred_term": "Urinary tract infection",
        "entity_type": "finding",
    },
    {
        "patterns": [r"deep vein thrombosis", r"\bdvt\b"],
        "cui": "128053003",
        "preferred_term": "Deep vein thrombosis",
        "entity_type": "finding",
    },
    {
        "patterns": [r"spinal anaesthesia", r"spinal anesthesia"],
        "cui": "231262008",
        "preferred_term": "Spinal anaesthesia",
        "entity_type": "procedure",
    },
    {
        "patterns": [r"physiotherapy", r"physical therapy"],
        "cui": "36298004",
        "preferred_term": "Physiotherapy",
        "entity_type": "procedure",
    },
]

# ---------------------------------------------------------------------------
# SNOMED CT → ICD-10 Reference Set  (subset covering sample patients)
# ---------------------------------------------------------------------------

_SNOMED_TO_ICD10: dict[str, dict] = {
    "57054005":  {"code": "I21.1", "description": "Acute transmural myocardial infarction of inferior wall"},
    "401303003": {"code": "I21.3", "description": "Acute transmural myocardial infarction of unspecified site"},
    "30145004":  {"code": "R57.0", "description": "Cardiogenic shock"},
    "85232009":  {"code": "I50.1", "description": "Left ventricular failure"},
    "44054006":  {"code": "E11.9", "description": "Type 2 diabetes mellitus without complications"},
    "38341003":  {"code": "I10",   "description": "Essential (primary) hypertension"},
    "13644009":  {"code": "E78.0", "description": "Pure hypercholesterolaemia"},
    "195951007": {"code": "J44.1", "description": "Chronic obstructive pulmonary disease with acute exacerbation"},
    "13645005":  {"code": "J44.0", "description": "Chronic obstructive pulmonary disease with acute lower respiratory infection"},
    "65710008":  {"code": "J96.1", "description": "Chronic respiratory failure"},
    "4473006":   {"code": "J98.0", "description": "Diseases of bronchus, not elsewhere classified"},
    "70995007":  {"code": "I27.0", "description": "Primary pulmonary hypertension"},
    "73562006":  {"code": "S72.0", "description": "Fracture of neck of femur"},
    "64859006":  {"code": "M81.0", "description": "Postmenopausal osteoporosis"},
    "2776000":   {"code": "F05.9", "description": "Delirium, unspecified"},
    "68566005":  {"code": "N39.0", "description": "Urinary tract infection, site not specified"},
    "128053003": {"code": "I80.2", "description": "Phlebitis and thrombophlebitis of other deep vessels of lower extremities"},
}

# ---------------------------------------------------------------------------
# SNOMED CT → OPCS-4 Reference Set  (subset covering sample patients)
# ---------------------------------------------------------------------------

_SNOMED_TO_OPCS4: dict[str, dict] = {
    "415070008": {"code": "K49.1", "description": "Percutaneous transluminal balloon angioplasty of coronary artery"},
    "229070002": {"code": "X92.4", "description": "Antiplatelet drug therapy"},
    "428311008": {"code": "E85.6", "description": "Non-invasive ventilation"},
    "372897005": {"code": "X29.4", "description": "Nebulised bronchodilator therapy"},
    "91554004":  {"code": "U19.2", "description": "Arterial blood gas sampling"},
    "52734007":  {"code": "W37.1", "description": "Primary total prosthetic replacement of hip joint using cement"},
    "179305001": {"code": "W37.1", "description": "Primary total prosthetic replacement of hip joint using cement"},
    "231262008": {"code": "A82.1", "description": "Spinal anaesthesia"},
    "36298004":  {"code": "X59.4", "description": "Physiotherapy NEC"},
}


# ---------------------------------------------------------------------------
# Tool 1 (MedCAT branch): ner_snomed
# ---------------------------------------------------------------------------

def ner_snomed(document_text: str) -> str:
    """
    Extract medical entities from clinical text using MedCAT NER+L.

    In production this calls the Clinical API, which loads a MedCAT model from
    a UMLS-licensed model pack and runs full transformer-based NER+L against
    the SNOMED CT concept graph (>350,000 concepts).  Each entity is linked
    to a SNOMED CUI with a confidence score from the model.

    This demo replaces the model with keyword pattern matching against the
    concepts relevant to the three sample patients.  Output schema is
    identical to the production tool.

    Args:
        document_text: Full text of the clinical document.

    Returns:
        JSON string with extracted SNOMED entities, CUIs, and entity types.
    """
    text_lower = document_text.lower()
    seen_cuis: set[str] = set()
    entities: list[dict] = []

    for concept in _CONCEPT_PATTERNS:
        for pattern in concept["patterns"]:
            if re.search(pattern, text_lower):
                cui = concept["cui"]
                if cui not in seen_cuis:
                    seen_cuis.add(cui)
                    # Find the matched span for context
                    m = re.search(pattern, text_lower)
                    start = max(0, m.start() - 40)
                    end = min(len(document_text), m.end() + 40)
                    entities.append({
                        "cui":            cui,
                        "preferred_term": concept["preferred_term"],
                        "entity_type":    concept["entity_type"],
                        "confidence":     0.92,  # simulated; production returns model probability
                        "context_snippet": document_text[start:end].strip(),
                        "ner_source":     "medcat_simulation",  # "medcat_model" in production
                    })
                break  # matched this concept, move to next

    return json.dumps({
        "total_entities": len(entities),
        "entities":       entities,
        "note":           (
            "Demo: keyword simulation. "
            "Production uses MedCAT transformer NER+L against full SNOMED CT graph."
        ),
    })


# ---------------------------------------------------------------------------
# Tool 2 (MedCAT branch): map_snomed_to_icd10
# ---------------------------------------------------------------------------

def map_snomed_to_icd10(entities_json: str) -> str:
    """
    Map SNOMED CT entities to ICD-10 codes using the official SNOMED CT → ICD-10
    Mapping Reference Set.

    In production this performs a database lookup against the SNOMED CT
    International Reference Set maintained by NHS Digital / IHTSDO, giving
    fully deterministic, auditable mappings with SNOMED CUI provenance.

    This demo uses a hardcoded subset of the same reference set covering the
    three sample patients.

    Args:
        entities_json: JSON string — the "entities" array from ner_snomed output.

    Returns:
        JSON string with ICD-10 codes, descriptions, and SNOMED CUI provenance.
    """
    try:
        data = json.loads(entities_json)
        if isinstance(data, dict):
            entities = data.get("entities", [])
        else:
            entities = data
    except (json.JSONDecodeError, TypeError) as exc:
        return json.dumps({"error": f"Invalid entities_json: {exc}"})

    findings = [e for e in entities if e.get("entity_type") == "finding"]
    icd10_codes: list[dict] = []
    unmapped: list[str] = []

    for entity in findings:
        cui = entity.get("cui", "")
        mapping = _SNOMED_TO_ICD10.get(cui)
        if mapping:
            icd10_codes.append({
                "snomed_cui":     cui,
                "preferred_term": entity.get("preferred_term", ""),
                "icd10_code":     mapping["code"],
                "icd10_description": mapping["description"],
                "confidence":     entity.get("confidence", 1.0),
                "mapping_source": "snomed_icd10_reference_set",
            })
        else:
            unmapped.append(f"{cui} ({entity.get('preferred_term', '')})")

    result: dict = {
        "total_icd10_codes": len(icd10_codes),
        "icd10_codes":       icd10_codes,
    }
    if unmapped:
        result["unmapped_cuis"] = unmapped

    return json.dumps(result)


# ---------------------------------------------------------------------------
# Tool 3 (MedCAT branch): map_snomed_to_opcs4
# ---------------------------------------------------------------------------

def map_snomed_to_opcs4(entities_json: str) -> str:
    """
    Map SNOMED CT entities to OPCS-4 codes using the official SNOMED CT → OPCS-4
    Mapping Reference Set (NHS Digital).

    In production this is a deterministic lookup against the NHS Digital
    SNOMED CT to OPCS-4 map, giving traceable provenance:
        Clinical text → SNOMED CUI → OPCS-4 code

    This demo uses a hardcoded subset covering the three sample patients.

    Args:
        entities_json: JSON string — the "entities" array from ner_snomed output.

    Returns:
        JSON string with OPCS-4 codes, descriptions, and SNOMED CUI provenance.
    """
    try:
        data = json.loads(entities_json)
        if isinstance(data, dict):
            entities = data.get("entities", [])
        else:
            entities = data
    except (json.JSONDecodeError, TypeError) as exc:
        return json.dumps({"error": f"Invalid entities_json: {exc}"})

    procedures = [e for e in entities if e.get("entity_type") == "procedure"]
    opcs4_codes: list[dict] = []
    unmapped: list[str] = []

    for entity in procedures:
        cui = entity.get("cui", "")
        mapping = _SNOMED_TO_OPCS4.get(cui)
        if mapping:
            opcs4_codes.append({
                "snomed_cui":      cui,
                "preferred_term":  entity.get("preferred_term", ""),
                "opcs4_code":      mapping["code"],
                "opcs4_description": mapping["description"],
                "confidence":      entity.get("confidence", 1.0),
                "mapping_source":  "snomed_opcs4_reference_set",
            })
        else:
            unmapped.append(f"{cui} ({entity.get('preferred_term', '')})")

    result: dict = {
        "total_opcs4_codes": len(opcs4_codes),
        "opcs4_codes":       opcs4_codes,
    }
    if unmapped:
        result["unmapped_cuis"] = unmapped

    return json.dumps(result)
