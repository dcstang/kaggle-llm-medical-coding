"""
Tools for the hackathon LLM medical coding demo.

Pipeline:
    search_documents  →  extract_entities  →  map_to_icd10 + map_to_opcs4

In production these tools talk to OpenSearch, LangExtract, and a Clinical API
microservice. Here they use in-memory sample data and direct LLM calls so the
demo runs without any infrastructure beyond a single API key.
"""

import json
import os
import textwrap
from typing import Optional

from sample_data import SAMPLE_PATIENTS, SAMPLE_DOCUMENTS


# ---------------------------------------------------------------------------
# Tool 1: search_documents
# ---------------------------------------------------------------------------

def search_documents(patient_id: str) -> str:
    """
    Retrieve clinical documents for a patient from the EHR.

    In production this queries an OpenSearch index containing discharge
    summaries, radiology reports, and clinic letters. Here it returns a
    curated sample discharge summary.

    Args:
        patient_id: Patient MRN/ID (e.g. "P001", "P002", "P003")

    Returns:
        JSON string with patient demographics and the discharge summary text.
    """
    patient = SAMPLE_PATIENTS.get(patient_id)
    if not patient:
        available = list(SAMPLE_PATIENTS.keys())
        return json.dumps({"error": f"Patient '{patient_id}' not found.", "available_patients": available})

    doc = SAMPLE_DOCUMENTS.get(patient_id)
    if not doc:
        return json.dumps({"error": f"No documents found for patient '{patient_id}'."})

    return json.dumps({
        "patient": patient,
        "documents": [
            {
                "doc_id": doc["doc_id"],
                "document_type": doc["document_type"],
                "text": doc["text"].strip(),
            }
        ],
    })


# ---------------------------------------------------------------------------
# Tool 2: extract_entities
# ---------------------------------------------------------------------------

_EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "entity_text":       {"type": "string"},
                    "entity_type":       {"type": "string", "enum": ["condition", "procedure_operation", "procedure_intervention"]},
                    "admission_relation": {"type": "string", "enum": ["acute", "chronic", "acute_on_chronic", "unknown"]},
                    "context_snippet":   {"type": "string"},
                },
                "required": ["entity_text", "entity_type", "admission_relation"],
            },
        }
    },
    "required": ["entities"],
}

_EXTRACT_PROMPT = textwrap.dedent("""\
    You are a clinical NLP specialist. Extract all medically relevant entities from the
    discharge summary below.

    For each entity record:
    - entity_text: the clinical term exactly as written (or normalised slightly for clarity)
    - entity_type: one of
        "condition"                    (diagnoses, diseases, findings)
        "procedure_operation"          (surgical operations)
        "procedure_intervention"       (non-surgical procedures, imaging, therapies)
    - admission_relation: one of
        "acute"          — new / directly related to this admission
        "chronic"        — pre-existing background condition
        "acute_on_chronic" — chronic condition with acute deterioration this admission
        "unknown"        — insufficient context to determine

    Return ONLY a JSON object with an "entities" array. No prose.

    DISCHARGE SUMMARY:
    {text}
""")


def extract_entities(doc_id: str, document_text: str) -> str:
    """
    Extract medical entities (conditions, procedures, operations) from a clinical document
    using an LLM.

    In production this uses LangExtract with character-level alignment back to the source
    text, enabling precise citation tracking. This simplified version returns entities with
    a context snippet instead.

    Args:
        doc_id:        Document identifier from search_documents.
        document_text: Full text of the clinical document to process.

    Returns:
        JSON string with extracted entities and their clinical attributes.
    """
    try:
        from litellm import completion
    except ImportError:
        return json.dumps({"error": "litellm not installed. Run: pip install litellm"})

    model = os.environ.get("DEMO_MODEL", "gemini/gemini-2.0-flash")
    prompt = _EXTRACT_PROMPT.format(text=document_text)

    try:
        resp = completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        raw = resp.choices[0].message.content
        data = json.loads(raw)
        entities = data.get("entities", [])
    except Exception as exc:
        return json.dumps({"error": f"Entity extraction failed: {exc}"})

    return json.dumps({
        "doc_id": doc_id,
        "total_entities": len(entities),
        "entities": entities,
    })


# ---------------------------------------------------------------------------
# Tool 3: map_to_icd10
# ---------------------------------------------------------------------------

_ICD10_PROMPT = textwrap.dedent("""\
    You are a clinical coding expert trained in ICD-10-CM/ICD-10 (UK).

    Map each condition entity below to the single most specific ICD-10 code.

    Rules:
    - Only map entities of entity_type "condition"
    - Choose the most specific code available
    - Include confidence (0.0–1.0) and a one-sentence clinical reasoning note
    - If an entity cannot be mapped, omit it (do not guess)

    Return ONLY a JSON object:
    {{
      "icd10_codes": [
        {{
          "source_entity":   "<entity_text>",
          "code":            "<ICD-10 code>",
          "description":     "<official ICD-10 description>",
          "admission_relation": "<acute|chronic|acute_on_chronic|unknown>",
          "confidence":      0.95,
          "reasoning":       "<one sentence>"
        }},
        ...
      ]
    }}

    ENTITIES:
    {entities_json}
""")


def map_to_icd10(entities_json: str) -> str:
    """
    Map extracted condition entities to ICD-10 diagnosis codes using an LLM.

    In production this calls a Clinical API microservice that routes to
    MedGemma 4B (self-hosted via vLLM, Google's clinically fine-tuned model)
    as the primary model, falling back to Gemini 2.5 Flash via a circuit breaker
    if MedGemma times out or fails. This simplified version calls the configured
    LLM directly.

    Args:
        entities_json: JSON string — the "entities" array from extract_entities output.
                       Pass ONLY entities, not the whole extract_entities response.

    Returns:
        JSON string with ICD-10 codes, descriptions, confidence scores and reasoning.
    """
    try:
        from litellm import completion
    except ImportError:
        return json.dumps({"error": "litellm not installed. Run: pip install litellm"})

    # Accept either the raw array or a wrapped object
    try:
        entities = json.loads(entities_json)
        if isinstance(entities, dict) and "entities" in entities:
            entities = entities["entities"]
    except (json.JSONDecodeError, TypeError) as exc:
        return json.dumps({"error": f"Invalid entities_json: {exc}"})

    # Keep only conditions
    conditions = [e for e in entities if e.get("entity_type") == "condition"]
    if not conditions:
        return json.dumps({"icd10_codes": [], "note": "No condition entities to map."})

    model = os.environ.get("DEMO_MODEL", "gemini/gemini-2.0-flash")
    prompt = _ICD10_PROMPT.format(entities_json=json.dumps(conditions, indent=2))

    try:
        resp = completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        raw = resp.choices[0].message.content
        data = json.loads(raw)
    except Exception as exc:
        return json.dumps({"error": f"ICD-10 mapping failed: {exc}"})

    return json.dumps({
        "total_codes": len(data.get("icd10_codes", [])),
        "icd10_codes": data.get("icd10_codes", []),
    })


# ---------------------------------------------------------------------------
# Tool 4: map_to_opcs4
# ---------------------------------------------------------------------------

_OPCS4_PROMPT = textwrap.dedent("""\
    You are a clinical coding expert trained in OPCS-4 (UK procedure classification).

    Map each procedure/operation entity below to the single most specific OPCS-4 code.

    Rules:
    - Only map entities of entity_type "procedure_operation" or "procedure_intervention"
    - Choose the most specific OPCS-4 code available
    - Include confidence (0.0–1.0) and a one-sentence clinical reasoning note
    - If an entity cannot be mapped to a valid OPCS-4 code, omit it

    Return ONLY a JSON object:
    {{
      "opcs4_codes": [
        {{
          "source_entity": "<entity_text>",
          "code":          "<OPCS-4 code>",
          "description":   "<official OPCS-4 description>",
          "entity_type":   "<procedure_operation|procedure_intervention>",
          "confidence":    0.90,
          "reasoning":     "<one sentence>"
        }},
        ...
      ]
    }}

    ENTITIES:
    {entities_json}
""")


def map_to_opcs4(entities_json: str) -> str:
    """
    Map extracted procedure/operation entities to OPCS-4 codes using an LLM.

    In production this is handled by the same Clinical API microservice as ICD-10,
    routing to MedGemma 4B (primary) → Gemini 2.5 Flash (fallback) with a
    separate OPCS-4 specialised prompt chain.

    Args:
        entities_json: JSON string — the "entities" array from extract_entities output.
                       Pass ONLY entities, not the whole extract_entities response.

    Returns:
        JSON string with OPCS-4 codes, descriptions, confidence scores and reasoning.
    """
    try:
        from litellm import completion
    except ImportError:
        return json.dumps({"error": "litellm not installed. Run: pip install litellm"})

    try:
        entities = json.loads(entities_json)
        if isinstance(entities, dict) and "entities" in entities:
            entities = entities["entities"]
    except (json.JSONDecodeError, TypeError) as exc:
        return json.dumps({"error": f"Invalid entities_json: {exc}"})

    procedures = [e for e in entities if e.get("entity_type") in ("procedure_operation", "procedure_intervention")]
    if not procedures:
        return json.dumps({"opcs4_codes": [], "note": "No procedure entities to map."})

    model = os.environ.get("DEMO_MODEL", "gemini/gemini-2.0-flash")
    prompt = _OPCS4_PROMPT.format(entities_json=json.dumps(procedures, indent=2))

    try:
        resp = completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        raw = resp.choices[0].message.content
        data = json.loads(raw)
    except Exception as exc:
        return json.dumps({"error": f"OPCS-4 mapping failed: {exc}"})

    return json.dumps({
        "total_codes": len(data.get("opcs4_codes", [])),
        "opcs4_codes": data.get("opcs4_codes", []),
    })
