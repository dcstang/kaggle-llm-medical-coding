# Cogstack Coder — Submission for The MedGemma Impact Challenge 2026

![CogStack Coder](images/top-logo-coder.png)

A self-contained demonstration of a **parallel multi-agent clinical coding pipeline**
using [Google ADK](https://google.github.io/adk-docs/) and
[LiteLLM](https://github.com/BerriAI/litellm).

Given a patient discharge summary the pipeline runs two independent coding
approaches in parallel — deterministic SNOMED CT (MedCAT) and generative LLM.

Both result sets are returned to the medical coder as a unified set of codes after comparison and validation in the production environment.

This is a sample of how we use agents in our solution, and in particular show how MedGemma 1.5 is used.

View our accompanying [Youtube video explainer as well.] (https://www.youtube.com/watch?v=2PU755rjyHo)
---

## Agentic Architecture

![Agentic flow](images/cogstack-coder-agents.png)

```bash
parallel_coding_pipeline  (SequentialAgent)
│
├─ document_fetcher  (Agent)
│    Tool: search_documents  →  fetches discharge summary
│    output_key: "fetched_document"
│
└─ parallel_coder  (ParallelAgent)  ← both branches run simultaneously
      │
      ├─ medcat_coding_specialist  (Agent)
      │    ner_snomed           →  MedCAT NER+L → SNOMED CUIs
      │    map_snomed_to_icd10  →  SNOMED CT Reference Set → ICD-10
      │    map_snomed_to_opcs4  →  SNOMED CT Reference Set → OPCS-4
      │    Provenance: text → SNOMED CUI → code  (deterministic, auditable)
      │    output_key: "medcat_coding_result"
      │
      └─ llm_medical_coder  (Agent)
           extract_entities  →  LLM NLP extraction (conditions, procedures)
           map_to_icd10      →  LLM code mapping with confidence scores
           map_to_opcs4      →  LLM code mapping with confidence scores
           output_key: "llm_coding_result"
```

The two approaches are **complementary**:

|                | MedCAT (deterministic)                    | LLM (contextual)                                          |
| -------------- | ----------------------------------------- | --------------------------------------------------------- |
| **Extraction** | Transformer NER+L against SNOMED CT graph | Free-text LLM prompt                                      |
| **Mapping**    | Official SNOMED CT Reference Sets         | LLM clinical coding expertise                             |
| **Provenance** | text → SNOMED CUI → code                  | text → entity → code                                      |
| **Strengths**  | Auditable, reproducible, no hallucination | Contextual, handles free text, picks up implicit findings |
| **Weaknesses** | Misses entities not in training vocab     | Can hallucinate codes; less auditable                     |

---

## How this compares to the full production system

| Feature               | This demo                                            | Production                                                     |
| --------------------- | ---------------------------------------------------- | -------------------------------------------------------------- |
| Document source       | In-memory sample data                                | OpenSearch EHR index (MIMIC-IV)                                |
| MedCAT NER            | Keyword pattern matching (simulated)                 | Transformer NER+L model via Clinical API microservice          |
| SNOMED CT mappings    | Hardcoded subset of real reference sets              | Full NHS Digital SNOMED CT Reference Sets                      |
| LLM entity extraction | Direct LLM prompt                                    | LangExtract with character-level alignment + citation tracking |
| LLM code mapping      | Direct LLM prompt                                    | MedGemma 1.5 4B (on-prem via vLLM) → Gemini 2.5 Flash fallback |
| Agent structure       | SequentialAgent + ParallelAgent (same as production) | Same, plus root routing agent + conversation agent             |
| Result merging        | None — both outputs returned independently           | Confidence-weighted merge in frontend                          |

### Where MedGemma 1.5 fits in production

```bash
Agent tool call  (map_to_icd10 / map_to_opcs4)
    │
    ▼
Clinical API microservice
    │
    ├─► MedGemma 4B  (primary model, hosted on-prem)
    │       │ on failure / timeout
    └─► Gemini 2.5 Flash  (fallback, via Google AI Studio)
```

MedGemma 1.5 is used specifically for **code mapping** because it
is fine-tuned on medical literature and coding guidelines, runs on-premise keeping data
within the trust boundary, and produces more precise codes than a general-purpose model.

Other examples where MedGemma 1.5 is called in the microservice:

- clinical document summarisation (ie. long discharge summaries)
- clinical entity recognition and attribute labelling (via langextract)
- reranking of ICD-10 and OPCS-4 codes by scoring its clinical significance

---

## Interface

![Coder UI](images/coder-interface.png)

In production, we run a fully custom React frontend, to support and demonstrate the agents' activities. This interface also lets medical coders interact with the clincial documents fluidly, ie. querying laboratory results, explaination of imaging results and other document search activities.

![Agents UI](images/coder-ui-interface.png)

This is a preview of our human-in-loop UI, where the medical coder is able to validate the specific location from which MedGemma 1.5 has picked up the diagnosis and codes from.

We are unable to release the code for the UI because it is proprietary.

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your API key
export GOOGLE_API_KEY=<your-key>
# or: export OPENAI_API_KEY=<your-key>  (set DEMO_MODEL=openai/gpt-4o)

# 3. Run with the ADK web UI
python -m google.adk.cli run agent.py

# 4. Or run in the terminal
python -m google.adk.cli run agent.py --no-web
```

Then ask:

> "Code patient P001"
> "Give me the ICD-10 and OPCS-4 codes for patient P002"

---

## Sample patients

| ID   | Name            | Clinical scenario                                             |
| ---- | --------------- | ------------------------------------------------------------- |
| P001 | James Thornton  | Inferior STEMI → percutaneous coronary intervention           |
| P002 | Margaret Osei   | Acute exacerbation of COPD + type 2 respiratory failure + NIV |
| P003 | Robert Kinnaird | Displaced neck of femur fracture → total hip replacement      |

Due to data sharing agreements, we are only able to synthesize patient data for this repository. It is possible to run these agents on the MIMIC-IV data if you already have approval and access.

---

## Configuration

| Variable         | Default                   | Description                                                        |
| ---------------- | ------------------------- | ------------------------------------------------------------------ |
| `DEMO_MODEL`     | `gemini/gemini-2.5-flash` | Any [LiteLLM model string](https://docs.litellm.ai/docs/providers) |
| `GOOGLE_API_KEY` | —                         | Required for Gemini models                                         |

---

## Project structure

```bash
root/
├── agent.py          # ADK agent definitions: SequentialAgent + ParallelAgent
├── tools.py          # LLM coding tools (extract_entities, map_to_icd10, map_to_opcs4)
├── medcat_tools.py   # Simulated MedCAT tools (ner_snomed, map_snomed_to_icd10/opcs4)
├── sample_data.py    # Three fictional-but-realistic discharge summaries
├── requirements.txt
└── README.md
```

## Thanks

Authors: Samuel Thio and David Tang

Thank you to the medical coding team at `Guys and St Thomas NHS Trust` headed by Leilei, and the `Cogstack` team (Thomas Searle, Mart Ratas, Adam Sutton, Nivethika) for the support.
