"""
contract_parser.py
------------------
High-level contract analysis orchestrator.

Combines OCR → preprocessing → NER into a single pipeline and adds
rule-based extraction for fields that transformers sometimes miss:
  - Obligor / Borrower name
  - Lender / Creditor name
  - Contract / Loan value
  - Maturity / Expiry date
  - All parties
  - Important clauses (numbered sections)
"""

import re
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

from src.ocr_extractor import extract_text
from src.preprocess import preprocess_legal_text, split_into_clauses
from src.ner_model import extract_entities, group_entities_by_label, Entity

logger = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Output data structure
# -------------------------------------------------------------------

@dataclass
class ContractAnalysis:
    """Complete analysis result for a single contract document."""

    # Raw & cleaned text
    raw_text: str = ""
    clean_text: str = ""

    # NER results
    entities: List[Entity] = field(default_factory=list)
    grouped_entities: Dict[str, List[str]] = field(default_factory=dict)

    # Rule-extracted structured fields
    obligors: List[str] = field(default_factory=list)
    lenders: List[str] = field(default_factory=list)
    parties: List[str] = field(default_factory=list)
    contract_value: Optional[str] = None
    maturity_date: Optional[str] = None
    signing_date: Optional[str] = None
    governing_law: Optional[str] = None

    # Clause extraction
    clauses: List[str] = field(default_factory=list)

    # Meta
    source_file: str = ""
    backend_used: str = ""

    def to_dict(self) -> Dict:
        return {
            "source_file": self.source_file,
            "backend_used": self.backend_used,
            "structured_fields": {
                "obligors": self.obligors,
                "lenders": self.lenders,
                "parties": self.parties,
                "contract_value": self.contract_value,
                "maturity_date": self.maturity_date,
                "signing_date": self.signing_date,
                "governing_law": self.governing_law,
            },
            "ner_entities": self.grouped_entities,
            "clauses_found": len(self.clauses),
            "top_clauses": self.clauses[:5],  # First 5 for preview
        }


# -------------------------------------------------------------------
# Rule-based extractors (complement the NER model)
# -------------------------------------------------------------------

# Money patterns: $1,000,000 / USD 5,000,000.00 / 5 million dollars
_MONEY_PATTERN = re.compile(
    r"(?:USD\s?|US\$|\$)\s?[\d,]+(?:\.\d{1,2})?(?:\s?(?:million|billion))?|"
    r"[\d,]+(?:\.\d{1,2})?\s?(?:million|billion)?\s?(?:US\s?dollars?|dollars?|USD)",
    re.IGNORECASE,
)

# Date patterns: January 1, 2024 / 01/01/2024 / 2024-01-01
_DATE_PATTERN = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2},?\s+\d{4}|"
    r"\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{4}\b|"
    r"\b\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2}\b",
    re.IGNORECASE,
)

# Party role patterns
_OBLIGOR_PATTERN = re.compile(
    r'(?:Obligor|Borrower|Debtor)["\s]*(?:is|means|refers to|,)?\s*'
    r'"?([A-Z][A-Za-z0-9\s\.,&\'-]{2,60}?)(?:"|\)|,|\s+(?:a|an|the|LLC|Inc|Corp|Ltd))',
    re.IGNORECASE,
)
_LENDER_PATTERN = re.compile(
    r'(?:Lender|Creditor|Bank)["\s]*(?:is|means|refers to|,)?\s*'
    r'"?([A-Z][A-Za-z0-9\s\.,&\'-]{2,60}?)(?:"|\)|,|\s+(?:a|an|the|LLC|Inc|Corp|Ltd))',
    re.IGNORECASE,
)
_MATURITY_PATTERN = re.compile(
    r"(?:maturity\s+date|due\s+date|expiry\s+date|matures?\s+on)[:\s]+([^\n\.]{5,50})",
    re.IGNORECASE,
)
_SIGNING_DATE_PATTERN = re.compile(
    r"(?:entered\s+into|dated|effective|executed)(?:\s+as\s+of)?\s+([^\n\.]{5,50})",
    re.IGNORECASE,
)
_GOV_LAW_PATTERN = re.compile(
    r"governed\s+by\s+(?:the\s+laws?\s+of\s+)?([A-Z][A-Za-z\s]{3,50})",
    re.IGNORECASE,
)


def _extract_rule_based(text: str, analysis: ContractAnalysis) -> None:
    """Fill structured fields using regex rules (in-place mutation)."""

    # Contract value — take the largest monetary amount as the primary value
    money_matches = _MONEY_PATTERN.findall(text)
    if money_matches:
        analysis.contract_value = money_matches[0]  # first mention often the headline amount

    # Dates
    date_matches = _DATE_PATTERN.findall(text)
    if date_matches:
        analysis.signing_date = date_matches[0] if date_matches else None

    maturity_match = _MATURITY_PATTERN.search(text)
    if maturity_match:
        analysis.maturity_date = maturity_match.group(1).strip()
    elif len(date_matches) >= 2:
        # Heuristic: second date in the document is often the maturity date
        analysis.maturity_date = date_matches[-1]

    # Obligors
    for m in _OBLIGOR_PATTERN.finditer(text):
        name = m.group(1).strip()
        if name and name not in analysis.obligors:
            analysis.obligors.append(name)

    # Lenders
    for m in _LENDER_PATTERN.finditer(text):
        name = m.group(1).strip()
        if name and name not in analysis.lenders:
            analysis.lenders.append(name)

    # Governing law
    gov_match = _GOV_LAW_PATTERN.search(text)
    if gov_match:
        analysis.governing_law = gov_match.group(1).strip()


# -------------------------------------------------------------------
# Main pipeline
# -------------------------------------------------------------------

def analyze_contract(
    file_path: Union[str, Path],
    backend: str = "auto",
    model_name: Optional[str] = None,
    ocr_dpi: int = 300,
    text_input: Optional[str] = None,
) -> ContractAnalysis:
    """
    Full contract analysis pipeline:
      1. OCR  →  raw text  (skipped if text_input is provided)
      2. Preprocess  →  clean text
      3. NER  →  entities
      4. Rule-based  →  structured fields
      5. Clause extraction

    Args:
        file_path:   Path to the contract file (PDF or image).
        backend:     NER backend — 'auto' | 'spacy' | 'transformers'.
        model_name:  Optional model override.
        ocr_dpi:     DPI for PDF rendering (higher = better OCR quality).
        text_input:  If provided, skip OCR and use this text directly
                     (useful for testing or when the PDF is text-based).

    Returns:
        ContractAnalysis dataclass populated with all extracted information.
    """
    analysis = ContractAnalysis(source_file=str(file_path), backend_used=backend)

    # ── Step 1: OCR ──────────────────────────────────────────────────
    if text_input:
        logger.info("Using provided text input (skipping OCR)")
        analysis.raw_text = text_input
    else:
        logger.info(f"[1/4] OCR extraction: {file_path}")
        analysis.raw_text = extract_text(file_path, dpi=ocr_dpi)

    # ── Step 2: Preprocessing ────────────────────────────────────────
    logger.info("[2/4] Preprocessing legal text …")
    analysis.clean_text = preprocess_legal_text(analysis.raw_text, verbose=False)

    # ── Step 3: NER ──────────────────────────────────────────────────
    logger.info(f"[3/4] Named Entity Recognition (backend={backend}) …")
    analysis.entities = extract_entities(
        analysis.clean_text, backend=backend, model_name=model_name
    )
    analysis.grouped_entities = group_entities_by_label(analysis.entities)

    # Merge NER parties into structured fields
    analysis.parties = list(
        set(
            analysis.grouped_entities.get("PERSON", [])
            + analysis.grouped_entities.get("ORG", [])
        )
    )

    # ── Step 4: Rule-based extraction ────────────────────────────────
    logger.info("[4/4] Rule-based structured field extraction …")
    _extract_rule_based(analysis.clean_text, analysis)

    # ── Step 5: Clause extraction ────────────────────────────────────
    analysis.clauses = split_into_clauses(analysis.clean_text)

    logger.info(
        f"Analysis complete: {len(analysis.entities)} entities, "
        f"{len(analysis.clauses)} clauses"
    )
    return analysis


def print_analysis_report(analysis: ContractAnalysis) -> None:
    """Pretty-print a contract analysis to the console."""
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  CONTRACT ANALYSIS REPORT")
    print(f"  Source: {analysis.source_file}")
    print(sep)

    print("\n📋 STRUCTURED FIELDS")
    print(f"  Obligors       : {analysis.obligors or 'Not found'}")
    print(f"  Lenders        : {analysis.lenders or 'Not found'}")
    print(f"  Contract Value : {analysis.contract_value or 'Not found'}")
    print(f"  Signing Date   : {analysis.signing_date or 'Not found'}")
    print(f"  Maturity Date  : {analysis.maturity_date or 'Not found'}")
    print(f"  Governing Law  : {analysis.governing_law or 'Not found'}")

    print("\n🔍 NER ENTITIES")
    for label, texts in analysis.grouped_entities.items():
        print(f"  {label:12s}: {', '.join(texts[:5])}")

    print(f"\n📑 CLAUSES DETECTED: {len(analysis.clauses)}")
    for i, clause in enumerate(analysis.clauses[:3], 1):
        print(f"  [{i}] {clause[:100].strip()} …")

    print(f"\n{sep}\n")


# -------------------------------------------------------------------
# CLI entry point
# -------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python -m src.contract_parser <contract_file> [--json]")
        sys.exit(1)

    result = analyze_contract(sys.argv[1])

    if "--json" in sys.argv:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print_analysis_report(result)
