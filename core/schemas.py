"""Pydantic schemas for strict LLM output validation.

These models are the contract between the LLM and the application.
Any field that is not present in the source clinical text MUST be returned
as ``None`` (or an empty list for collections) by the LLM. The Pydantic
validation layer rejects malformed structures, which is the first line of
defense against hallucinated content reaching downstream consumers.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class TimelineEventCategory(str, Enum):
    """Canonical categories for clinical timeline events.

    Constraining the LLM to a closed enum prevents free-form labels that
    would otherwise fragment the timeline taxonomy across patients.
    """

    SYMPTOM_ONSET = "symptom_onset"
    CONSULTATION = "consultation"
    DIAGNOSTIC_TEST = "diagnostic_test"
    DIAGNOSIS = "diagnosis"
    MEDICATION = "medication"
    PROCEDURE = "procedure"
    FOLLOW_UP = "follow_up"
    HOSPITALIZATION = "hospitalization"
    OTHER = "other"


class PatientTimelineEvent(BaseModel):
    """A single, atomic clinical event extracted from the source note."""

    event_date: Optional[date] = Field(
        default=None,
        description=(
            "ISO-8601 date of the event. MUST be null if no explicit or "
            "unambiguous relative date is present in the source text."
        ),
    )
    relative_time: Optional[str] = Field(
        default=None,
        description=(
            "Original temporal expression from the note when no absolute "
            "date can be computed (e.g. '3 days ago', 'last week')."
        ),
    )
    category: TimelineEventCategory = Field(
        ...,
        description="Closed-vocabulary category for the event.",
    )
    title: str = Field(
        ...,
        min_length=1,
        max_length=120,
        description="Short, neutral label of the event (no interpretation).",
    )
    description: str = Field(
        ...,
        min_length=1,
        description="Verbatim or near-verbatim quote supporting the event.",
    )

    @field_validator("title", "description")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        return value.strip()


class SOAPNote(BaseModel):
    """SOAP-format clinical note.

    Each section is optional because real-world notes are frequently
    incomplete; forcing the LLM to fabricate missing sections would
    directly violate the safety guidelines applied in the system prompt.
    """

    subjective: Optional[str] = Field(
        default=None,
        description="Patient-reported symptoms, history, and concerns.",
    )
    objective: Optional[str] = Field(
        default=None,
        description="Observable, measurable findings: vitals, exam, results.",
    )
    assessment: Optional[str] = Field(
        default=None,
        description="Clinical impression / differential as stated in the note.",
    )
    plan: Optional[str] = Field(
        default=None,
        description="Documented next steps: tests, treatments, follow-ups.",
    )


class ExtractionMetadata(BaseModel):
    """Provenance and confidence metadata for downstream auditability."""

    source_language: Optional[str] = Field(
        default=None,
        description="ISO 639-1 code detected from the source text.",
    )
    unresolved_terms: List[str] = Field(
        default_factory=list,
        description=(
            "Acronyms, abbreviations or ambiguous terms the model could "
            "not resolve from the provided text alone."
        ),
    )
    extraction_warnings: List[str] = Field(
        default_factory=list,
        description=(
            "Any reservations the model has about the extraction "
            "(e.g. conflicting dates, missing patient identifiers)."
        ),
    )


class ClinicalResponse(BaseModel):
    """Top-level response object returned by the LLM client."""

    soap: SOAPNote
    timeline: List[PatientTimelineEvent] = Field(default_factory=list)
    metadata: ExtractionMetadata = Field(default_factory=ExtractionMetadata)
