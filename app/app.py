"""
app.py  —  Contract Analysis System  |  Streamlit Dashboard
Launch: streamlit run app/app.py
"""

import sys
import os
import re
import tempfile
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from src.preprocess import preprocess_legal_text
from src.ner_model import extract_entities, group_entities_by_label
from src.contract_parser import (
    analyze_contract,
    ContractAnalysis,
    _extract_rule_based,
    split_into_clauses,
)

# ── Page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Contract Analysis System",
    page_icon="📄",
    layout="centered",
)

# ── Custom CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Hide Streamlit chrome */
    #MainMenu, footer, header { visibility: hidden; }

    /* Page background */
    .stApp { background-color: #f5f6fa; }

    /* Title */
    .main-title {
        font-size: 2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.25rem;
    }
    .main-subtitle {
        color: #6b7280;
        font-size: 0.95rem;
        margin-bottom: 2rem;
    }

    /* Result card */
    .result-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1.75rem 2rem;
        margin-top: 1.5rem;
    }
    .result-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #111827;
        border-bottom: 2px solid #e5e7eb;
        padding-bottom: 0.6rem;
        margin-bottom: 1.2rem;
        letter-spacing: 0.03em;
    }

    /* Entity section */
    .entity-section { margin-bottom: 1.1rem; }
    .entity-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.4rem;
    }
    .entity-item {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.35rem 0;
        color: #374151;
        font-size: 0.95rem;
        border-bottom: 1px solid #f3f4f6;
    }
    .entity-item:last-child { border-bottom: none; }
    .bullet {
        width: 7px; height: 7px;
        border-radius: 50%;
        display: inline-block;
        flex-shrink: 0;
    }

    /* Highlight text colours */
    .hl-person { background: #dcfce7; color: #166534; border-radius: 3px; padding: 1px 4px; }
    .hl-org    { background: #dbeafe; color: #1e40af; border-radius: 3px; padding: 1px 4px; }
    .hl-date   { background: #fef3c7; color: #92400e; border-radius: 3px; padding: 1px 4px; }
    .hl-money  { background: #f3e8ff; color: #6b21a8; border-radius: 3px; padding: 1px 4px; }
    .hl-gpe    { background: #fee2e2; color: #991b1b; border-radius: 3px; padding: 1px 4px; }

    /* Upload area styling */
    [data-testid="stFileUploader"] { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# ── Label config ─────────────────────────────────────────────────────
LABEL_CONFIG = {
    "PERSON": {"display": "Person",       "color": "#16a34a", "hl_class": "hl-person"},
    "ORG":    {"display": "Organization", "color": "#2563eb", "hl_class": "hl-org"},
    "DATE":   {"display": "Date",         "color": "#d97706", "hl_class": "hl-date"},
    "MONEY":  {"display": "Money",        "color": "#7c3aed", "hl_class": "hl-money"},
    "GPE":    {"display": "Location",     "color": "#dc2626", "hl_class": "hl-gpe"},
}

DEMO_CONTRACT = """
LOAN AGREEMENT

This Loan Agreement (the "Agreement") is entered into as of March 1, 2024,
by and between:

  Obligor: GlobalTech Innovations Inc., a corporation duly organized and
  existing under the laws of Delaware, United States ("Borrower"),

  and

  Lender: First National Bank of New York ("Lender"), a banking institution
  incorporated in New York.

ARTICLE 1 — LOAN AMOUNT AND PURPOSE

1.1 The Lender agrees to provide a loan of $10,000,000.00 (Ten Million Dollars)
to the Borrower for the purpose of expanding its manufacturing operations.

ARTICLE 2 — INTEREST RATE

2.1 The loan shall bear interest at a rate of 5.5% per annum.

ARTICLE 3 — MATURITY DATE

3.1 The loan shall mature on December 31, 2027. All outstanding principal and
accrued interest shall be due and payable on the Maturity Date.

ARTICLE 4 — GOVERNING LAW

4.1 This Agreement shall be governed by and construed in accordance with the
laws of the State of New York.

SIGNATORIES:
  Jane Doe, CEO — GlobalTech Innovations Inc.
  Robert Johnson, Director — First National Bank of New York
"""


def highlight_text(text: str, grouped: dict) -> str:
    """Wrap entity mentions in the contract text with colour spans."""
    import html
    pairs = []
    for label, cfg in LABEL_CONFIG.items():
        for ent_text in grouped.get(label, []):
            if len(ent_text) > 2:
                pairs.append((ent_text, label, cfg["hl_class"]))
    pairs.sort(key=lambda x: len(x[0]), reverse=True)

    result = html.escape(text)
    for ent_text, label, cls in pairs:
        escaped_ent = re.escape(html.escape(ent_text))
        result = re.sub(
            escaped_ent,
            f'<span class="{cls}">{html.escape(ent_text)}</span>',
            result,
            count=3,
        )
    return result.replace("\n", "<br>")


def render_results(grouped: dict, clean_text: str) -> None:
    """Render the extracted entities result card."""

    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="result-title">📋 Extracted Contract Information</div>',
        unsafe_allow_html=True,
    )

    found_any = False
    for label, cfg in LABEL_CONFIG.items():
        items = grouped.get(label, [])
        if not items:
            continue
        found_any = True
        color = cfg["color"]
        display = cfg["display"]

        st.markdown(
            f'<div class="entity-section">'
            f'<div class="entity-label" style="color:{color};">{display}</div>',
            unsafe_allow_html=True,
        )
        for item in items:
            st.markdown(
                f'<div class="entity-item">'
                f'<span class="bullet" style="background:{color};"></span>'
                f'{item}</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    if not found_any:
        st.markdown(
            '<p style="color:#6b7280;font-style:italic;">No entities detected.</p>',
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Highlighted text (collapsible) ───────────────────────────────
    with st.expander("🔍 View highlighted contract text"):
        highlighted = highlight_text(clean_text, grouped)
        st.markdown(
            f'<div style="font-family:monospace;font-size:0.85rem;'
            f'line-height:1.7;background:#fafafa;padding:1rem;'
            f'border-radius:8px;border:1px solid #e5e7eb;">'
            f'{highlighted}</div>',
            unsafe_allow_html=True,
        )


def run_analysis(uploaded_file=None) -> ContractAnalysis:
    """Run the full pipeline and return a ContractAnalysis object."""
    if uploaded_file is None:
        clean = preprocess_legal_text(DEMO_CONTRACT)
        entities = extract_entities(clean, backend="auto")
        grouped = group_entities_by_label(entities)
        analysis = ContractAnalysis(
            source_file="demo_contract.txt",
            backend_used="auto",
            raw_text=DEMO_CONTRACT,
            clean_text=clean,
            entities=entities,
            grouped_entities=grouped,
        )
        analysis.parties = list(set(grouped.get("PERSON", []) + grouped.get("ORG", [])))
        _extract_rule_based(clean, analysis)
        analysis.clauses = split_into_clauses(clean)
    else:
        suffix = Path(uploaded_file.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        try:
            analysis = analyze_contract(tmp_path, backend="auto")
        finally:
            os.unlink(tmp_path)

    return analysis


# ════════════════════════════════════════════════════════════════════
# UI Layout
# ════════════════════════════════════════════════════════════════════

st.markdown('<p class="main-title">📄 Contract Analysis System</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="main-subtitle">Upload a contract to extract key entities automatically.</p>',
    unsafe_allow_html=True,
)

# ── File uploader ─────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload Contract",
    type=["pdf", "png", "jpg", "jpeg"],
    label_visibility="collapsed",
)

use_demo = False
if uploaded_file is None:
    use_demo = st.checkbox("Use built-in demo contract", value=True)

# ── Analyse button ────────────────────────────────────────────────────
clicked = st.button("Analyse Contract", type="primary", use_container_width=True)

if clicked:
    with st.spinner("Analysing…"):
        try:
            file_input = None if use_demo else uploaded_file
            analysis = run_analysis(file_input)
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            logging.exception("Analysis error")
            st.stop()

    render_results(analysis.grouped_entities, analysis.clean_text)
