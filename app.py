"""Streamlit entrypoint for the Med-Workflow Structurer."""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from core.llm_client import ClinicalLLMClient, LLMClientError
from core.schemas import ClinicalResponse
from core.timeline_builder import build_mermaid_timeline

try:
    from streamlit_mermaid import st_mermaid

    _HAS_MERMAID_COMPONENT = True
except ImportError:  # pragma: no cover - optional dependency
    _HAS_MERMAID_COMPONENT = False


load_dotenv()

st.set_page_config(
    page_title="Med-Workflow Structurer",
    page_icon=None,
    layout="wide",
)


SAMPLE_NOTE = """\
Patient is a 58-year-old male presenting on 2026-04-28 with a 3-day history
of intermittent retrosternal chest discomfort radiating to the left arm,
associated with diaphoresis. Symptoms started on 2026-04-25 after physical
exertion. He reports a similar but milder episode last month. Past medical
history of hypertension, on amlodipine 5mg daily since 2024. Today's vitals:
BP 152/94, HR 88, SpO2 97% on room air. ECG showed nonspecific ST-T changes.
Troponin I drawn, results pending. Plan: admit for observation, repeat
troponin in 6 hours, cardiology consult tomorrow, start aspirin 81mg daily.
Follow-up in 1 week if discharged.
"""


def _render_mermaid(diagram: str) -> None:
    """Render a Mermaid diagram, falling back to an HTML iframe."""
    if _HAS_MERMAID_COMPONENT:
        st_mermaid(diagram, height="500px")
        return

    html = f"""
    <div class="mermaid">
{diagram}
    </div>
    <script type="module">
      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
      mermaid.initialize({{ startOnLoad: true, securityLevel: 'loose' }});
    </script>
    """
    st.components.v1.html(html, height=520, scrolling=True)


def _run_extraction(text: str) -> ClinicalResponse | None:
    try:
        client = ClinicalLLMClient()
    except LLMClientError as exc:
        st.error(str(exc))
        return None

    with st.spinner("Extracting structured clinical data..."):
        try:
            return client.extract(text)
        except LLMClientError as exc:
            st.error(f"Extraction failed: {exc}")
        except ValidationError as exc:  # pragma: no cover - defensive
            st.error(f"Schema validation error: {exc}")
    return None


def main() -> None:
    st.title("Med-Workflow Structurer")
    st.caption(
        "Convert unstructured clinical notes into validated SOAP data and "
        "a dynamic patient timeline."
    )

    with st.sidebar:
        st.header("About")
        st.markdown(
            "- Strict Pydantic-validated LLM output\n"
            "- Anti-shortcut-learning system prompt\n"
            "- Mermaid Gantt timeline rendering\n"
            "- Designed for MedTech SaaS integration"
        )
        st.divider()
        if st.button("Load sample clinical note", use_container_width=True):
            st.session_state["clinical_text"] = SAMPLE_NOTE

    clinical_text = st.text_area(
        "Raw clinical note or voice transcript",
        key="clinical_text",
        height=260,
        placeholder="Paste a dictated memo, transcript, or free-text note...",
    )

    submitted = st.button("Structure clinical note", type="primary")

    if not submitted:
        return

    if not clinical_text or not clinical_text.strip():
        st.warning("Please provide some clinical text first.")
        return

    response = _run_extraction(clinical_text)
    if response is None:
        return

    soap_col, timeline_col = st.columns(2)

    with soap_col:
        st.subheader("Structured SOAP note")
        st.json(response.soap.model_dump())

        st.subheader("Extraction metadata")
        st.json(response.metadata.model_dump())

    with timeline_col:
        st.subheader("Patient timeline")
        diagram = build_mermaid_timeline(response.timeline)
        _render_mermaid(diagram)

        with st.expander("Mermaid source"):
            st.code(diagram, language="mermaid")

    st.subheader("Full validated response")
    st.json(response.model_dump(mode="json"))


if __name__ == "__main__":
    main()
