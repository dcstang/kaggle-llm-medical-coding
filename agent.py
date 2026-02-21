"""
LLM Medical Coding Agent — Hackathon Demo
==========================================

A self-contained agent that demonstrates the full LLM-based clinical coding
pipeline in a single process.  No OpenSearch, no MedCAT, no microservices.

Production architecture (for context):
    ┌─────────────────────────────────────────────────────────┐
    │  Orchestrator Agent                                     │
    │    ├─ Document Fetcher subagent  → OpenSearch EHR index │
    │    ├─ MedCAT subagent           → deterministic NER     │
    │    └─ LLM Coder subagent        → LangExtract + Gemini  │
    │                                    + Clinical API microservice:       │
    │                                        MedGemma 4B (self-hosted, primary) │
    │                                        → Gemini 2.5 Flash (fallback)  │
    └─────────────────────────────────────────────────────────┘

This demo (single agent):
    ┌──────────────────────────────────────┐
    │  medical_coding_agent               │
    │    ├─ search_documents   (in-memory) │
    │    ├─ extract_entities   (LLM)       │
    │    ├─ map_to_icd10       (LLM)       │
    │    └─ map_to_opcs4       (LLM)       │
    └──────────────────────────────────────┘

Configuration (environment variables):
    DEMO_MODEL         LiteLLM model string (default: gemini/gemini-2.0-flash)
    GOOGLE_API_KEY     Required if using Gemini models
    OPENAI_API_KEY     Required if using OpenAI models

Quick start:
    pip install google-adk litellm
    export GOOGLE_API_KEY=<your key>
    python -m google.adk.cli run agent.py          # web UI
    python -m google.adk.cli run agent.py --no-web # terminal
"""

import sys
import os
import textwrap

# Allow imports from this folder when run as part of the parent project
sys.path.insert(0, os.path.dirname(__file__))

from google.adk.agents import Agent
from tools import search_documents, extract_entities, map_to_icd10, map_to_opcs4


INSTRUCTION = textwrap.dedent("""\
    You are a clinical coding assistant. Your task is to produce a complete set of
    ICD-10 diagnosis codes and OPCS-4 procedure codes for a patient episode by
    following a strict four-step pipeline.

    === AVAILABLE PATIENTS ===
    P001 — James Thornton  (Cardiology: inferior STEMI + PCI)
    P002 — Margaret Osei   (Respiratory: acute COPD exacerbation + NIV)
    P003 — Robert Kinnaird (Orthopaedics: neck of femur fracture + THR)

    === PIPELINE (follow in order, do NOT skip steps) ===

    STEP 1 — search_documents(patient_id)
      • Retrieve the patient's discharge summary.
      • Extract the doc_id and the full document text from the result.

    STEP 2 — extract_entities(doc_id, document_text)
      • Pass the doc_id and the complete document text.
      • You will receive a list of medical entities with entity_type and
        admission_relation attributes.
      • Save the "entities" array — you need it for Steps 3 and 4.

    STEP 3 — map_to_icd10(entities_json)
      • Pass the entities array as a JSON string.
      • You will receive ICD-10 codes for all condition entities.

    STEP 4 — map_to_opcs4(entities_json)
      • Pass the same entities array as a JSON string.
      • You will receive OPCS-4 codes for all procedure entities.

    === FINAL OUTPUT ===
    After completing all four steps, write a structured summary:

    **Patient:** <name> (<MRN>)

    **ICD-10 Diagnosis Codes**
    | Code | Description | Admission relation | Confidence |
    |------|-------------|-------------------|------------|
    (one row per code, acute conditions first)

    **OPCS-4 Procedure Codes**
    | Code | Description | Confidence |
    |------|-------------|------------|
    (one row per code)

    **Summary:** <2-3 sentences describing the episode clinically and noting any
    coding decisions of interest>

    === RULES ===
    - Complete ALL four steps before writing the final summary.
    - Never invent or guess codes — only report what the tools return.
    - If a tool returns an error, report it clearly and stop.
""")


root_agent = Agent(
    name="medical_coding_agent",
    model=os.environ.get("DEMO_MODEL", "gemini/gemini-2.0-flash"),
    description="LLM-based clinical coding agent for ICD-10 and OPCS-4",
    instruction=INSTRUCTION,
    tools=[
        search_documents,
        extract_entities,
        map_to_icd10,
        map_to_opcs4,
    ],
)
