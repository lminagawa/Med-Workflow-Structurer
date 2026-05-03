"""Claude API client tuned for reliable clinical extraction.

The system prompt below is the core safety primitive of this service.
It is engineered to mitigate three well-documented failure modes of LLMs
in medical contexts:

1. **Shortcut learning** -- the tendency to rely on superficial cues
   ("the note mentions chest pain, therefore MI") instead of the full
   clinical picture. We explicitly forbid inferring diagnoses that are
   not stated in the source text.
2. **Hallucination** -- fabricating dates, dosages, lab values, or
   diagnoses. We enforce a "if not in the text, return null" rule.
3. **Format drift** -- silently producing free-form prose instead of
   the JSON schema we depend on. We pin the output to a Pydantic schema
   and validate every response.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

from anthropic import Anthropic
from pydantic import ValidationError

from core.schemas import ClinicalResponse

DEFAULT_MODEL = "claude-opus-4-7"
MAX_TOKENS = 4096

SYSTEM_PROMPT = """You are a clinical documentation extraction engine for a
regulated healthcare workflow. Your only job is to convert unstructured
clinical text (dictations, voice transcripts, free-text notes) into a
strictly-validated JSON object describing a SOAP note and a chronological
timeline of clinical events.

# Hard safety rules (non-negotiable)

1. GROUNDING: Every field you emit MUST be directly supported by the source
   text. If the source does not state something, return null for scalar
   fields and an empty array for list fields. Never infer diagnoses,
   dosages, vitals, or dates that are not literally present.
2. NO SHORTCUT LEARNING: Do not rely on stereotyped symptom-to-diagnosis
   mappings (e.g. "chest pain implies cardiac event"). Only record an
   assessment if the clinician has stated it. A symptom is a symptom, not
   a diagnosis.
3. NO CLINICAL ADVICE: You are a structuring tool, not a clinician. Never
   add recommendations, warnings, or treatment suggestions that are not
   already in the source.
4. UNCERTAINTY IS DATA: If a term is ambiguous or an abbreviation is
   unfamiliar in the given context, list it under
   metadata.unresolved_terms instead of guessing.
5. TEMPORAL HONESTY: Only populate event_date with an absolute ISO-8601
   date if the source text contains an absolute date OR a relative date
   that can be unambiguously resolved against an explicit reference date
   in the same text. Otherwise, leave event_date null and put the original
   phrase in relative_time.
6. NEUTRAL LANGUAGE: Use neutral, descriptive event titles. Do not
   editorialize.

# Output contract

You MUST respond with a single JSON object and nothing else -- no prose,
no markdown fences, no commentary. The object must validate against this
schema:

{
  "soap": {
    "subjective": string | null,
    "objective":  string | null,
    "assessment": string | null,
    "plan":       string | null
  },
  "timeline": [
    {
      "event_date":    "YYYY-MM-DD" | null,
      "relative_time": string | null,
      "category": one of [
        "symptom_onset", "consultation", "diagnostic_test",
        "diagnosis", "medication", "procedure", "follow_up",
        "hospitalization", "other"
      ],
      "title":       string,
      "description": string
    }
  ],
  "metadata": {
    "source_language":     string | null,
    "unresolved_terms":    [string],
    "extraction_warnings": [string]
  }
}

If the input text is not a clinical note, return all SOAP fields as null,
an empty timeline, and add an extraction warning explaining the mismatch.
"""


class LLMClientError(RuntimeError):
    """Raised when the LLM response cannot be parsed or validated."""


class ClinicalLLMClient:
    """Thin wrapper around the Anthropic SDK that returns validated objects."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = MAX_TOKENS,
    ) -> None:
        resolved_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise LLMClientError(
                "ANTHROPIC_API_KEY is not set. Add it to your environment "
                "or .env file before calling the LLM client."
            )
        self._client = Anthropic(api_key=resolved_key)
        self._model = model
        self._max_tokens = max_tokens

    def extract(self, clinical_text: str) -> ClinicalResponse:
        """Run extraction on a raw clinical note and return a validated object."""

        if not clinical_text or not clinical_text.strip():
            raise LLMClientError("Clinical text is empty.")

        message = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=0.0,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Extract the SOAP note and timeline from the "
                        "following clinical text. Respond with JSON only.\n\n"
                        "<clinical_text>\n"
                        f"{clinical_text.strip()}\n"
                        "</clinical_text>"
                    ),
                }
            ],
        )

        raw_text = _join_text_blocks(message.content)
        payload = _parse_json_payload(raw_text)

        try:
            return ClinicalResponse.model_validate(payload)
        except ValidationError as exc:
            raise LLMClientError(
                "LLM output failed schema validation. This is treated as a "
                "hard failure to avoid leaking malformed clinical data "
                "downstream."
            ) from exc


def _join_text_blocks(content: Any) -> str:
    """Concatenate all text blocks returned by the Messages API."""
    chunks = []
    for block in content or []:
        text = getattr(block, "text", None)
        if text:
            chunks.append(text)
    return "".join(chunks).strip()


def _parse_json_payload(raw_text: str) -> Dict[str, Any]:
    """Parse the model output into a dict, tolerating fenced code blocks."""
    if not raw_text:
        raise LLMClientError("LLM returned an empty response.")

    candidate = raw_text.strip()
    if candidate.startswith("```"):
        # Strip leading ```json / ``` and trailing ``` if present.
        candidate = candidate.strip("`")
        if candidate.lower().startswith("json"):
            candidate = candidate[4:]
        candidate = candidate.strip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LLMClientError(
            "LLM did not return valid JSON. Refusing to proceed."
        ) from exc

    if not isinstance(parsed, dict):
        raise LLMClientError("LLM JSON payload must be an object.")
    return parsed
