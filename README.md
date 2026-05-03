# Med-Workflow Structurer

A production-minded reference implementation of a clinical workflow
microservice: it ingests unstructured clinical text (dictated memos, voice
transcripts, free-form notes) and emits **schema-validated SOAP data** plus
a **dynamic patient timeline**, ready to feed an EHR, an analytics layer, or
a downstream LLM agent.

The project is intentionally compact and well-typed to highlight the parts
of the pipeline that matter for a regulated MedTech SaaS: prompt design,
output validation, and deterministic post-processing.

## Why this exists

Off-the-shelf LLMs are remarkable summarizers but unsafe primary sources for
clinical data. Two failure modes show up immediately when you point them at
real notes:

1. **Shortcut learning.** The model latches onto a single keyword
   (*"chest pain"*) and confidently emits a stereotyped diagnosis the
   clinician never wrote. In a healthcare workflow, that is a defect, not
   a feature.
2. **Format drift.** Free-form prose silently replaces the JSON your
   downstream services expect, and the bug only surfaces in production.

This project demonstrates a pattern that addresses both: a heavily
constrained system prompt, paired with a Pydantic-validated response
contract that fails closed.

## Architecture

```
app.py                 Streamlit UI -- text input, SOAP view, timeline view
core/
  schemas.py           Pydantic models (the LLM contract)
  llm_client.py        Anthropic SDK wrapper + safety system prompt
  timeline_builder.py  Validated events -> Mermaid Gantt syntax
```

The boundary between modules is the Pydantic schema. The LLM never talks
directly to the UI: it returns JSON, the JSON is validated into a
`ClinicalResponse`, and only validated objects flow into the renderer. This
is the same shape you would deploy as a FastAPI microservice behind an EHR
or an HL7/FHIR gateway -- swap `app.py` for a router and the core package
travels unchanged.

### Data contract

`core/schemas.py` defines:

- `SOAPNote` -- four optional sections (Subjective, Objective, Assessment,
  Plan). Optionality is deliberate: real notes are incomplete, and forcing
  the model to fill in missing sections invites hallucination.
- `PatientTimelineEvent` -- a closed-vocabulary `category` enum, an
  optional ISO-8601 `event_date`, an optional `relative_time` phrase, plus
  a neutral `title` and a quote-anchored `description`.
- `ExtractionMetadata` -- `unresolved_terms` and `extraction_warnings`
  give the model an explicit channel for uncertainty so it doesn't have to
  bury it inside the clinical fields.
- `ClinicalResponse` -- the top-level object the rest of the system
  consumes.

Validation failures raise `LLMClientError` and are surfaced to the user as
hard errors, never silently coerced.

## Prompting strategy: mitigating shortcut learning

The system prompt in `core/llm_client.py` codifies six non-negotiable
rules. The most important ones:

- **Grounding.** Every emitted field must be supported by the source
  text. If it isn't there, return `null` (or `[]`). No paraphrase-driven
  inference.
- **No shortcut learning.** The prompt explicitly forbids
  symptom-to-diagnosis shortcuts. Symptoms are recorded as symptoms; an
  assessment is only recorded if the clinician stated one.
- **Temporal honesty.** Absolute dates are only emitted when the source
  text contains an absolute date or a relative date with an unambiguous
  reference. Otherwise the original phrase is preserved in
  `relative_time`.
- **Uncertainty as data.** Ambiguous abbreviations and unresolved terms
  are routed into `metadata.unresolved_terms` instead of being guessed.
- **Format pinning.** The model is told to return a single JSON object
  matching the documented schema, with no prose or fences. Sampling
  temperature is fixed at `0.0`.

Combined, these constraints push the LLM into a narrow extraction role
where the dangerous behaviors (creative diagnosis, fabricated dosages,
invented dates) are out-of-policy by construction, and the validation
layer catches the residual failures.

## Timeline rendering

`core/timeline_builder.py` deterministically converts the validated event
list into a Mermaid Gantt definition. Events with absolute dates are
plotted at their real date; events that only carry a relative phrase are
laid out sequentially against a reference date so the chart still
renders, with the original phrase preserved in the task label. Categories
become Gantt sections in a stable, clinically-meaningful order.

This step contains zero LLM calls -- once the data is validated, the
visualization is pure, testable code.

## Running locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env       # then edit .env and add your ANTHROPIC_API_KEY
streamlit run app.py
```

The sidebar has a "Load sample clinical note" button that drops a
realistic dictation into the text area for a one-click demo.

## Production-readiness notes

- **Stateless core.** `core/` performs no I/O beyond the Anthropic call,
  which makes it trivial to lift into a FastAPI handler, a Lambda, or a
  worker behind a queue.
- **Strict validation at the boundary.** The Pydantic layer is your audit
  point: log `ClinicalResponse.model_dump_json()` to your warehouse and
  you have a fully structured trace of every extraction.
- **Deterministic visualization.** No LLM call participates in the
  Mermaid generation, so chart output is reproducible from the same
  validated payload.
- **Observability hooks.** `metadata.unresolved_terms` and
  `metadata.extraction_warnings` are first-class fields, so the model's
  uncertainty is structured data you can alert on.
- **Drop-in for HL7/FHIR pipelines.** `SOAPNote` maps cleanly onto
  `Composition` resources, and `PatientTimelineEvent` onto
  `Observation` / `Encounter` / `MedicationStatement` depending on
  category.

## Disclaimer

This project is a portfolio reference implementation. It is **not** a
medical device and must not be used for clinical decision-making.
