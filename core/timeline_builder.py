"""Convert validated timeline events into Mermaid.js syntax.

We render the timeline as a Mermaid Gantt chart because it is the most
widely-supported diagram type for date-anchored events and degrades
gracefully when only relative dates are available (we synthesize a
sequential offset from a reference date).
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import List, Sequence

from core.schemas import PatientTimelineEvent, TimelineEventCategory

_SECTION_ORDER: List[TimelineEventCategory] = [
    TimelineEventCategory.SYMPTOM_ONSET,
    TimelineEventCategory.CONSULTATION,
    TimelineEventCategory.DIAGNOSTIC_TEST,
    TimelineEventCategory.DIAGNOSIS,
    TimelineEventCategory.MEDICATION,
    TimelineEventCategory.PROCEDURE,
    TimelineEventCategory.HOSPITALIZATION,
    TimelineEventCategory.FOLLOW_UP,
    TimelineEventCategory.OTHER,
]

_SECTION_LABELS = {
    TimelineEventCategory.SYMPTOM_ONSET: "Symptom Onset",
    TimelineEventCategory.CONSULTATION: "Consultations",
    TimelineEventCategory.DIAGNOSTIC_TEST: "Diagnostic Tests",
    TimelineEventCategory.DIAGNOSIS: "Diagnoses",
    TimelineEventCategory.MEDICATION: "Medications",
    TimelineEventCategory.PROCEDURE: "Procedures",
    TimelineEventCategory.HOSPITALIZATION: "Hospitalizations",
    TimelineEventCategory.FOLLOW_UP: "Follow-ups",
    TimelineEventCategory.OTHER: "Other",
}

_EMPTY_CHART = (
    "gantt\n"
    "    title Patient Timeline (no events extracted)\n"
    "    dateFormat YYYY-MM-DD\n"
    "    section No data\n"
    "    Awaiting input :milestone, 1970-01-01, 0d\n"
)


def build_mermaid_timeline(
    events: Sequence[PatientTimelineEvent],
    reference_date: date | None = None,
) -> str:
    """Return a Mermaid Gantt definition rendering the given events.

    Events without an absolute ``event_date`` are placed sequentially
    relative to ``reference_date`` (defaults to today) so the chart still
    renders coherently. Their original temporal phrasing is preserved in
    the task label.
    """

    if not events:
        return _EMPTY_CHART

    anchor = reference_date or date.today()
    grouped: dict[TimelineEventCategory, List[PatientTimelineEvent]] = {}
    for event in events:
        grouped.setdefault(event.category, []).append(event)

    lines: List[str] = [
        "gantt",
        "    title Patient Clinical Timeline",
        "    dateFormat YYYY-MM-DD",
        "    axisFormat %Y-%m-%d",
    ]

    relative_offset = 0
    for category in _SECTION_ORDER:
        bucket = grouped.get(category)
        if not bucket:
            continue
        lines.append(f"    section {_SECTION_LABELS[category]}")
        for event in bucket:
            label = _format_label(event)
            task_id = f"t{relative_offset}"
            if event.event_date is not None:
                lines.append(
                    f"    {label} :{task_id}, "
                    f"{event.event_date.isoformat()}, 1d"
                )
            else:
                synthetic_date = anchor + timedelta(days=relative_offset)
                lines.append(
                    f"    {label} :{task_id}, "
                    f"{synthetic_date.isoformat()}, 1d"
                )
                relative_offset += 1

    return "\n".join(lines) + "\n"


def _format_label(event: PatientTimelineEvent) -> str:
    """Build a Mermaid-safe task label for a single event."""
    base = event.title.replace(":", " -").replace("#", "").strip()
    if event.event_date is None and event.relative_time:
        suffix = event.relative_time.replace(":", " -").replace("#", "").strip()
        return f"{base} ({suffix})"
    return base
