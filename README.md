# LLM Medical Coding — Hackathon Demo

A self-contained demonstration of LLM-based clinical coding using
[Google ADK](https://google.github.io/adk-docs/) and
[LiteLLM](https://github.com/BerriAI/litellm).

Given a patient discharge summary the agent extracts medical entities and maps
them to standardised codes — **ICD-10** (diagnoses) and **OPCS-4** (procedures) —
purely through sequential LLM tool calls.

---

## Pipeline

```
search_documents  ──►  extract_entities  ──►  map_to_icd10
                                          └──►  map_to_opcs4
```

| Step | Tool | What it does |
|------|------|-------------|
| 1 | `search_documents` | Returns patient demographics + discharge summary text |
| 2 | `extract_entities` | LLM extracts conditions, procedures and operations with admission relation tags |
| 3 | `map_to_icd10` | LLM maps condition entities to ICD-10 codes with confidence scores |
| 4 | `map_to_opcs4` | LLM maps procedure entities to OPCS-4 codes with confidence scores |

### How this compares to the full production system

| Feature | This demo | Production |
|---------|-----------|------------|
| Document source | In-memory sample data | OpenSearch EHR index (MIMIC-IV) |
| Entity extraction | Direct LLM prompt | LangExtract + character-level alignment + citation tracking |
| Code mapping | Direct LLM prompt | **MedGemma 4B** (self-hosted, fine-tuned on clinical coding) → Gemini fallback via circuit breaker |
| NER approach | LLM only | Parallel: deterministic MedCAT (SNOMED→ICD-10) + LLM |
| Agent structure | Single agent | Orchestrator + Document Fetcher + MedCAT + LLM Coder subagents |
| Ranking | None | Confidence-weighted merge of MedCAT and LLM outputs |

### Where MedGemma fits in production

In production the `map_to_icd10` and `map_to_opcs4` steps do **not** call a general-purpose LLM directly.
Instead they POST to a **Clinical API microservice** that runs a model router:

```
Agent tool call
    │
    ▼
Clinical API  /api/coding/map-icd10-llm
    │
    ├─► MedGemma 4B  (primary — Google's clinically fine-tuned model, self-hosted via vLLM)
    │       │ on failure / timeout
    └─► Gemini 2.5 Flash  (fallback, via Google AI Studio)
```

MedGemma is specifically used for the **code mapping step** because:
- It is fine-tuned on medical literature and clinical coding guidelines
- It runs on-premise, keeping patient data within the trust boundary
- It produces more precise ICD-10/OPCS-4 codes than general-purpose models for common clinical scenarios

Entity extraction (`extract_entities`) uses **LangExtract + Gemini** in production — MedGemma is
not used there because the extraction task benefits more from a larger context window.

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your API key
cp .env.example .env
# edit .env with your GOOGLE_API_KEY (or OPENAI_API_KEY)

# 3. Run with the ADK web UI
python -m google.adk.cli run agent.py

# 4. Or run in the terminal
python -m google.adk.cli run agent.py --no-web
```

Then ask:
> "Code patient P001"
> "Give me the ICD-10 and OPCS-4 codes for patient P003"

---

## Sample patients

| ID | Name | Clinical scenario |
|----|------|-------------------|
| P001 | James Thornton | Inferior STEMI → percutaneous coronary intervention |
| P002 | Margaret Osei | Acute exacerbation of COPD + type 2 respiratory failure + NIV |
| P003 | Robert Kinnaird | Displaced neck of femur fracture → total hip replacement |

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `DEMO_MODEL` | `gemini/gemini-2.0-flash` | Any [LiteLLM model string](https://docs.litellm.ai/docs/providers) |
| `GOOGLE_API_KEY` | — | Required for Gemini models |
| `OPENAI_API_KEY` | — | Required for OpenAI models |

---

## Project structure

```
hackathon_demo/
├── agent.py        # ADK agent definition + system prompt
├── tools.py        # Four tool functions with LLM calls via LiteLLM
├── sample_data.py  # Three fictional-but-realistic discharge summaries
├── requirements.txt
└── .env.example
```
