"""
Parallel Medical Coding Agent — Hackathon Demo
===============================================

Demonstrates the production multi-agent architecture in a self-contained form:

    ┌─────────────────────────────────────────────────────────────────────┐
    │  parallel_coding_pipeline  (SequentialAgent)                        │
    │    │                                                                 │
    │    ├─ document_fetcher  (Agent)                                     │
    │    │     Tool: search_documents  (in-memory sample data)            │
    │    │     output_key="fetched_document"                              │
    │    │                                                                 │
    │    └─ parallel_coder  (ParallelAgent)  ← runs both branches at once │
    │          │                                                           │
    │          ├─ medcat_coding_specialist  (Agent)                        │
    │          │    Tools: ner_snomed → map_snomed_to_icd10               │
    │          │                       → map_snomed_to_opcs4              │
    │          │    Approach: deterministic SNOMED CT lookups              │
    │          │    output_key="medcat_coding_result"                     │
    │          │                                                           │
    │          └─ llm_medical_coder  (Agent)                              │
    │               Tools: extract_entities → map_to_icd10               │
    │                                       → map_to_opcs4               │
    │               Approach: LLM prompt-based extraction + mapping       │
    │               output_key="llm_coding_result"                        │
    └─────────────────────────────────────────────────────────────────────┘

Production differences (noted in each tool's docstring):
  - document_fetcher  → queries OpenSearch EHR index (MIMIC-IV)
  - medcat tools      → real MedCAT transformer model via Clinical API microservice
  - llm tools         → LangExtract with character-level citation tracking;
                        code mapping via MedGemma 4B (primary) → Gemini (fallback)

Configuration (environment variables):
    DEMO_MODEL         LiteLLM model string (default: gemini/gemini-2.0-flash)
    GOOGLE_API_KEY     Required if using Gemini models
    OPENAI_API_KEY     Required if using OpenAI models

Quick start:
    pip install google-adk litellm
    export GOOGLE_API_KEY=<your key>
    python -m google.adk.cli run agent.py          # web UI
    python -m google.adk.cli run agent.py --no-web # terminal

Then prompt: "Code patient P001"
"""

import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(__file__))

from google.adk.agents import Agent, SequentialAgent, ParallelAgent

from tools import search_documents, extract_entities, map_to_icd10, map_to_opcs4
from medcat_tools import ner_snomed, map_snomed_to_icd10, map_snomed_to_opcs4

MODEL = os.environ.get("DEMO_MODEL", "gemini/gemini-2.0-flash")

# ---------------------------------------------------------------------------
# Stage 1: Document Fetcher
# Searches for patient documents and stores the result in session state
# so that both parallel branches can read it.
# ---------------------------------------------------------------------------

_DOCUMENT_FETCHER_INSTRUCTION = textwrap.dedent("""\
    You are a document retrieval agent.

    === AVAILABLE PATIENTS ===
    P001 — James Thornton  (Cardiology: inferior STEMI + PCI)
    P002 — Margaret Osei   (Respiratory: acute COPD exacerbation + NIV)
    P003 — Robert Kinnaird (Orthopaedics: neck of femur fracture + THR)

    Your job:
    1. Call search_documents(patient_id) with the patient ID requested by the user.
    2. Return ONLY the raw JSON result from that tool — no commentary, no formatting.

    The JSON you return is stored as "fetched_document" and passed automatically
    to the MedCAT and LLM coding agents running in parallel after you finish.

    If the patient ID is not provided, ask for it before calling the tool.
""")

document_fetcher = Agent(
    name="document_fetcher",
    model=MODEL,
    description="Retrieves patient documents and stores them for the parallel coding agents.",
    instruction=_DOCUMENT_FETCHER_INSTRUCTION,
    output_key="fetched_document",
    tools=[search_documents],
)


# ---------------------------------------------------------------------------
# Stage 2a: MedCAT Coding Specialist (deterministic branch)
# Reads fetched_document from session state, runs MedCAT NER, maps codes
# via SNOMED CT reference sets.
# ---------------------------------------------------------------------------

_MEDCAT_INSTRUCTION = textwrap.dedent("""\
    You are a MedCAT medical coding specialist.

    The document fetcher has already retrieved the patient's discharge summary
    and stored it as {fetched_document}.

    === YOUR APPROACH ===
    MedCAT uses a transformer-based NER+L model to identify medical entities and
    link them to SNOMED CT concepts (CUIs).  Those CUIs are then mapped
    deterministically using the official SNOMED CT Reference Sets:
      • SNOMED CT → ICD-10 Reference Set  (NHS Digital / IHTSDO)
      • SNOMED CT → OPCS-4 Reference Set  (NHS Digital)

    This gives a fully auditable coding chain:
        Clinical text  →  SNOMED CUI  →  ICD-10 / OPCS-4 code

    (In this demo the MedCAT model is simulated by keyword matching against
    realistic SNOMED CUIs; the mapping lookups use real reference set data.)

    === MANDATORY WORKFLOW ===

    STEP 1 — Extract entities with MedCAT NER
    - Parse {fetched_document} to get the discharge summary text.
    - Call: ner_snomed(document_text=<the text>)
    - Save the returned "entities" array for steps 2 and 3.

    STEP 2 — Map to ICD-10 (deterministic)
    - Call: map_snomed_to_icd10(entities_json=<JSON string of the entities array>)

    STEP 3 — Map to OPCS-4 (deterministic)
    - Call: map_snomed_to_opcs4(entities_json=<JSON string of the entities array>)

    STEP 4 — Final output
    - Do NOT call any more tools.
    - Write a structured summary:

    **MedCAT Results — <Patient Name> (<MRN>)**

    **ICD-10 Diagnosis Codes** *(via SNOMED CT Reference Set)*
    | SNOMED CUI | ICD-10 | Description |
    |------------|--------|-------------|
    (one row per code)

    **OPCS-4 Procedure Codes** *(via SNOMED CT Reference Set)*
    | SNOMED CUI | OPCS-4 | Description |
    |------------|--------|-------------|
    (one row per code)

    **Provenance:** MedCAT NER → SNOMED CT → reference set mapping (deterministic)

    === RULES ===
    - Complete ALL four steps before writing output.
    - Never invent codes — only report what the tools return.
    - If fetched_document is missing, stop and report the error.
""")

medcat_agent = Agent(
    name="medcat_coding_specialist",
    model=MODEL,
    description=(
        "Deterministic SNOMED CT-based coding agent. "
        "Runs MedCAT NER then maps CUIs to ICD-10/OPCS-4 via reference sets."
    ),
    instruction=_MEDCAT_INSTRUCTION,
    output_key="medcat_coding_result",
    tools=[ner_snomed, map_snomed_to_icd10, map_snomed_to_opcs4],
)


# ---------------------------------------------------------------------------
# Stage 2b: LLM Medical Coder (contextual / generative branch)
# Reads fetched_document from session state, uses LLM-based NLP extraction
# and direct LLM code mapping.
# ---------------------------------------------------------------------------

_LLM_CODER_INSTRUCTION = textwrap.dedent("""\
    You are an LLM-based medical coding specialist.

    The document fetcher has already retrieved the patient's discharge summary
    and stored it as {fetched_document}.

    === YOUR APPROACH ===
    You use a large language model to:
    1. Extract medical entities from free text (conditions, procedures, operations)
       with contextual understanding and admission-relation tagging.
    2. Map those entities directly to ICD-10 and OPCS-4 codes using clinical
       coding expertise embedded in the model's weights.

    In production, step 1 uses LangExtract (character-level entity alignment
    enabling precise citation back to source text).  Steps 2–3 route to
    MedGemma 4B (Google's clinically fine-tuned model, self-hosted via vLLM)
    with Gemini 2.5 Flash as a circuit-breaker fallback.

    === MANDATORY WORKFLOW ===

    STEP 1 — Parse the fetched document
    - Read {fetched_document} to get the doc_id and document text.

    STEP 2 — Extract entities with LLM NLP
    - Call: extract_entities(doc_id=<doc_id>, document_text=<text>)
    - Save the returned "entities" array for steps 3 and 4.

    STEP 3 — Map to ICD-10 (LLM)
    - Call: map_to_icd10(entities_json=<JSON string of the entities array>)

    STEP 4 — Map to OPCS-4 (LLM)
    - Call: map_to_opcs4(entities_json=<JSON string of the entities array>)

    STEP 5 — Final output
    - Do NOT call any more tools.
    - Write a structured summary:

    **LLM Results — <Patient Name> (<MRN>)**

    **ICD-10 Diagnosis Codes** *(LLM extraction + mapping)*
    | Code | Description | Admission relation | Confidence |
    |------|-------------|-------------------|------------|
    (acute conditions first)

    **OPCS-4 Procedure Codes** *(LLM extraction + mapping)*
    | Code | Description | Confidence |
    |------|-------------|------------|

    **Approach:** LLM entity extraction → direct LLM code mapping

    === RULES ===
    - Complete ALL five steps before writing output.
    - Never invent codes — only report what the tools return.
    - If fetched_document is missing, stop and report the error.
""")

llm_agent = Agent(
    name="llm_medical_coder",
    model=MODEL,
    description=(
        "LLM-based coding agent using prompt-driven entity extraction "
        "and direct LLM code mapping."
    ),
    instruction=_LLM_CODER_INSTRUCTION,
    output_key="llm_coding_result",
    tools=[extract_entities, map_to_icd10, map_to_opcs4],
)


# ---------------------------------------------------------------------------
# Stage 2: Parallel Coder — runs MedCAT and LLM branches simultaneously
# ---------------------------------------------------------------------------

parallel_coder = ParallelAgent(
    name="parallel_coder",
    description=(
        "Runs MedCAT (deterministic) and LLM (contextual) coding in parallel, "
        "producing independent results for comparison and validation."
    ),
    sub_agents=[medcat_agent, llm_agent],
)


# ---------------------------------------------------------------------------
# Root agent: Sequential pipeline
#   document_fetcher  →  parallel_coder (medcat ‖ llm)
# ---------------------------------------------------------------------------

root_agent = SequentialAgent(
    name="parallel_coding_pipeline",
    description=textwrap.dedent("""\
        Parallel medical coding pipeline.

        Stage 1 — document_fetcher: retrieves the patient discharge summary.
        Stage 2 — parallel_coder:  runs MedCAT and LLM coding simultaneously:
          • medcat_coding_specialist: deterministic SNOMED CT → ICD-10/OPCS-4
          • llm_medical_coder:        LLM extraction + LLM code mapping

        Both branches produce independent results, enabling side-by-side
        comparison and confidence-weighted validation.
    """),
    sub_agents=[document_fetcher, parallel_coder],
)
