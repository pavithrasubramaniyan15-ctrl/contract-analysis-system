"""
preprocess.py
-------------
Legal text preprocessing pipeline.

Cleans and normalises raw OCR output before it is fed into NLP models.
Legal documents contain many artefacts (headers, footers, page numbers,
excessive whitespace, special characters) that hurt NER accuracy if left
in place.  This module provides a layered cleaning approach.
"""

import re
import unicodedata
import logging
from typing import List

logger = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Individual cleaning helpers
# -------------------------------------------------------------------

def remove_ocr_artifacts(text: str) -> str:
    """
    Remove common OCR noise such as:
      - Stray pipe characters used as table borders
      - Repeated underscores / dashes used as dividers
      - Bullet/box characters from scanned forms
    """
    # Remove table-border-style characters
    text = re.sub(r"[|]{2,}", " ", text)
    # Remove long runs of dashes or underscores (horizontal rules)
    text = re.sub(r"[-_]{4,}", " ", text)
    # Remove bullet/box artefacts common in scanned PDFs
    text = re.sub(r"[■□▪▸●•◦◆◇○]", "", text)
    return text


def normalize_whitespace(text: str) -> str:
    """
    Collapse multiple spaces, tabs, and blank lines into single
    spaces / newlines so that downstream tokenisers work correctly.
    """
    # Replace tabs with a single space
    text = text.replace("\t", " ")
    # Collapse runs of spaces
    text = re.sub(r" {2,}", " ", text)
    # Collapse runs of blank lines into a single blank line
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def remove_page_markers(text: str) -> str:
    """
    Strip page-number markers inserted by the OCR extractor
    (e.g. '--- Page 3 ---') so they don't confuse the NER model.
    """
    text = re.sub(r"---\s*Page\s*\d+\s*---", "", text, flags=re.IGNORECASE)
    return text


def normalize_unicode(text: str) -> str:
    """
    Normalize unicode characters to their closest ASCII equivalents
    (e.g. fancy quotes → straight quotes, em-dash → hyphen).
    Keeps characters that cannot be mapped rather than dropping them.
    """
    # NFKD decomposition followed by re-encoding to ASCII where possible
    normalized = unicodedata.normalize("NFKD", text)
    # Replace common typographic substitutes explicitly
    replacements = {
        "\u2018": "'",  # left single quotation mark
        "\u2019": "'",  # right single quotation mark
        "\u201c": '"',  # left double quotation mark
        "\u201d": '"',  # right double quotation mark
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2026": "...",  # horizontal ellipsis
        "\u00a0": " ",  # non-breaking space
    }
    for orig, replacement in replacements.items():
        normalized = normalized.replace(orig, replacement)
    return normalized


def fix_hyphenation(text: str) -> str:
    """
    Re-join words that were hyphenated across line breaks by the OCR engine
    (e.g. 'obli-\ngor' → 'obligor').
    """
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return text


def remove_noise_lines(text: str) -> str:
    """
    Drop lines that are clearly noise:
      - Lines with only digits (page numbers)
      - Very short lines (≤ 2 meaningful characters)
      - Lines composed entirely of punctuation / symbols
    """
    cleaned_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        # Skip pure numeric lines (page numbers, section IDs)
        if re.fullmatch(r"\d+", stripped):
            continue
        # Skip very short lines
        if len(stripped) <= 2:
            continue
        # Skip lines that are only punctuation/symbols
        if stripped and all(not c.isalnum() for c in stripped):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def expand_legal_abbreviations(text: str) -> str:
    """
    Expand common legal abbreviations so the NER model can recognise
    entity types more reliably.
    """
    abbreviations = {
        r"\bCo\.\b": "Company",
        r"\bCorp\.\b": "Corporation",
        r"\bInc\.\b": "Incorporated",
        r"\bLtd\.\b": "Limited",
        r"\bLLC\b": "Limited Liability Company",
        r"\bLLP\b": "Limited Liability Partnership",
        r"\bAgt\.\b": "Agreement",
        r"\bAmt\.\b": "Amount",
        r"\bRef\.\b": "Reference",
        r"\bNo\.\b": "Number",
        r"\bDt\.\b": "Date",
        r"\bExec\.\b": "Executed",
    }
    for pattern, replacement in abbreviations.items():
        text = re.sub(pattern, replacement, text)
    return text


# -------------------------------------------------------------------
# Public API
# -------------------------------------------------------------------

def preprocess_legal_text(raw_text: str, verbose: bool = False) -> str:
    """
    Full preprocessing pipeline for raw OCR output from legal contracts.

    Pipeline order:
      1. Normalize unicode
      2. Remove page markers
      3. Fix OCR hyphenation
      4. Remove OCR artefacts
      5. Remove noise lines
      6. Expand legal abbreviations
      7. Normalize whitespace (final pass)

    Args:
        raw_text: Raw string from OCR extractor.
        verbose:  If True, log character count at each step.

    Returns:
        Cleaned and normalised text string.
    """
    steps = [
        ("Unicode normalisation", normalize_unicode),
        ("Page marker removal", remove_page_markers),
        ("Hyphenation fix", fix_hyphenation),
        ("OCR artefact removal", remove_ocr_artifacts),
        ("Noise line removal", remove_noise_lines),
        ("Legal abbreviation expansion", expand_legal_abbreviations),
        ("Whitespace normalisation", normalize_whitespace),
    ]

    text = raw_text
    for step_name, fn in steps:
        text = fn(text)
        if verbose:
            logger.info(f"After '{step_name}': {len(text)} chars")

    logger.info(f"Preprocessing complete. Final length: {len(text)} chars")
    return text


def split_into_sentences(text: str) -> List[str]:
    """
    Split preprocessed legal text into sentences.
    Uses a simple regex approach aware of common legal sentence patterns
    (numbered clauses, subsections, etc.).

    Returns:
        List of sentence strings.
    """
    # Split on '. ', '.\n', '! ', '? ' — but not abbreviations like 'No.'
    sentence_endings = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\(])")
    sentences = sentence_endings.split(text)
    return [s.strip() for s in sentences if s.strip()]


def split_into_clauses(text: str) -> List[str]:
    """
    Split text into numbered clauses (e.g., '1.', '2.1', 'Article 3').
    Useful for clause-level analysis.

    Returns:
        List of clause text blocks.
    """
    clause_pattern = re.compile(
        r"(?=(?:\b(?:Article|Section|Clause|Schedule)\s+\d+|\d+\.\d*\s))",
        re.IGNORECASE
    )
    clauses = clause_pattern.split(text)
    return [c.strip() for c in clauses if c.strip()]


# -------------------------------------------------------------------
# Quick test
# -------------------------------------------------------------------
if __name__ == "__main__":
    sample = """--- Page 1 ---
    THIS  AGREEMENT  (the  "Agt.")  is  entered  into  as  of  January  1,  2024,
    by  and  between  Acme  Corp.  (the  "Obligor")  and  Beta  Inc.  (the  "Lender").

    1.  LOAN  AMOUNT

    The  Lender  agrees  to  loan  the  sum  of  $5,000,000.00  (Five  Million
    Dollars)  to  the  Obligor.

    2.  MATURITY  DATE

    The  loan  shall  mature  on  December  31,  2026.
    """
    clean = preprocess_legal_text(sample, verbose=True)
    print("\n=== CLEANED TEXT ===")
    print(clean)
    print("\n=== CLAUSES ===")
    for i, clause in enumerate(split_into_clauses(clean), 1):
        print(f"[{i}] {clause[:80]}...")
