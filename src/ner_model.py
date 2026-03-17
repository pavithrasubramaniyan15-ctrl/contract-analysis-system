"""
ner_model.py
------------
Named Entity Recognition (NER) for legal contract analysis.

Supports two backends (auto-detected based on what is installed):
  1. spaCy  – fast, lightweight, works offline (default preferred)
  2. HuggingFace Transformers – higher accuracy, requires more RAM

Entity types extracted:
  PERSON  – individual names (signatories, representatives)
  ORG     – company / organisation names
  DATE    – dates (signing date, maturity date, expiry date)
  MONEY   – monetary amounts (contract value, loan amounts)
  GPE     – geopolitical entities (countries, cities)
  LAW     – references to laws, acts, regulations (spaCy only)
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------
# Data structure for a single entity
# -------------------------------------------------------------------

@dataclass
class Entity:
    text: str          # The surface form of the entity (e.g. "Acme Corp.")
    label: str         # Entity type (PERSON, ORG, DATE, MONEY …)
    start: int         # Character start offset in source text
    end: int           # Character end offset in source text
    confidence: float = 1.0  # Model confidence score (0–1), if available

    def to_dict(self) -> Dict:
        return {
            "text": self.text,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "confidence": round(self.confidence, 4),
        }


# -------------------------------------------------------------------
# spaCy backend
# -------------------------------------------------------------------

def _load_spacy_model(model_name: str = "en_core_web_sm"):
    """
    Load a spaCy language model.
    Falls back through smaller models if the requested one isn't installed.
    """
    import spacy

    fallback_models = [model_name, "en_core_web_sm", "en_core_web_md"]
    for model in fallback_models:
        try:
            nlp = spacy.load(model)
            logger.info(f"Loaded spaCy model: {model}")
            return nlp
        except OSError:
            logger.warning(f"spaCy model '{model}' not found, trying next …")

    # If none found, prompt user to download
    raise OSError(
        "No spaCy English model found. Install one with:\n"
        "  python -m spacy download en_core_web_sm"
    )


def extract_entities_spacy(
    text: str,
    model_name: str = "en_core_web_sm",
    target_labels: Optional[List[str]] = None,
) -> List[Entity]:
    """
    Extract named entities using spaCy.

    Args:
        text:          Preprocessed legal text.
        model_name:    spaCy model to load.
        target_labels: If provided, only return entities with these labels.

    Returns:
        List of Entity objects.
    """
    nlp = _load_spacy_model(model_name)
    doc = nlp(text)

    entities = []
    for ent in doc.ents:
        if target_labels and ent.label_ not in target_labels:
            continue
        entities.append(
            Entity(
                text=ent.text.strip(),
                label=ent.label_,
                start=ent.start_char,
                end=ent.end_char,
            )
        )

    logger.info(f"spaCy found {len(entities)} entities")
    return entities


# -------------------------------------------------------------------
# HuggingFace Transformers backend
# -------------------------------------------------------------------

def extract_entities_transformers(
    text: str,
    model_name: str = "dslim/bert-base-NER",
    target_labels: Optional[List[str]] = None,
    chunk_size: int = 400,
) -> List[Entity]:
    """
    Extract named entities using a HuggingFace transformer NER model.

    Because transformer models have a max token limit (~512 tokens),
    long documents are processed in overlapping chunks and results merged.

    Args:
        text:          Preprocessed legal text.
        model_name:    HuggingFace model ID (must be a token-classification model).
        target_labels: If provided, filter to these entity types.
        chunk_size:    Approximate characters per chunk (default 400).

    Returns:
        List of Entity objects.
    """
    from transformers import pipeline

    logger.info(f"Loading HuggingFace NER pipeline: {model_name}")
    ner_pipeline = pipeline(
        "ner",
        model=model_name,
        aggregation_strategy="simple",  # merges B-/I- tokens into spans
    )

    # Split text into overlapping chunks to handle long documents
    chunks = _chunk_text(text, chunk_size=chunk_size, overlap=50)
    entities = []
    offset = 0

    for chunk_text, chunk_start in chunks:
        results = ner_pipeline(chunk_text)
        for r in results:
            # Map HuggingFace labels (PER→PERSON, LOC→GPE, etc.)
            label = _normalize_hf_label(r["entity_group"])
            if target_labels and label not in target_labels:
                continue
            entities.append(
                Entity(
                    text=r["word"].strip(),
                    label=label,
                    start=chunk_start + r["start"],
                    end=chunk_start + r["end"],
                    confidence=float(r["score"]),
                )
            )

    # Remove duplicates (same text + label)
    entities = _deduplicate(entities)
    logger.info(f"HuggingFace NER found {len(entities)} entities")
    return entities


def _chunk_text(text: str, chunk_size: int, overlap: int):
    """Yield (chunk_text, start_offset) tuples for sliding-window chunking."""
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        yield text[start:end], start
        if end == len(text):
            break
        start += chunk_size - overlap


def _normalize_hf_label(label: str) -> str:
    """Map HuggingFace entity group names to standard labels."""
    mapping = {
        "PER": "PERSON",
        "ORG": "ORG",
        "LOC": "GPE",
        "MISC": "MISC",
        "DATE": "DATE",
        "MONEY": "MONEY",
        "TIME": "TIME",
    }
    return mapping.get(label.upper(), label.upper())


def _deduplicate(entities: List[Entity]) -> List[Entity]:
    """Remove duplicate entities (same text + label, keep highest confidence)."""
    seen: Dict[tuple, Entity] = {}
    for ent in entities:
        key = (ent.text.lower(), ent.label)
        if key not in seen or ent.confidence > seen[key].confidence:
            seen[key] = ent
    return list(seen.values())


# -------------------------------------------------------------------
# Public API — auto-selects backend
# -------------------------------------------------------------------

TARGET_LABELS = ["PERSON", "ORG", "DATE", "MONEY", "GPE", "LAW"]


def extract_entities(
    text: str,
    backend: str = "auto",
    model_name: Optional[str] = None,
) -> List[Entity]:
    """
    Extract legal entities from preprocessed contract text.

    Args:
        text:       Preprocessed legal text string.
        backend:    'spacy' | 'transformers' | 'auto'
                    'auto' tries spaCy first, falls back to transformers.
        model_name: Override the default model for the chosen backend.

    Returns:
        List of Entity objects sorted by start offset.
    """
    if backend == "spacy":
        return _run_spacy(text, model_name)
    elif backend == "transformers":
        return _run_transformers(text, model_name)
    else:  # auto
        try:
            import spacy  # noqa: F401
            return _run_spacy(text, model_name)
        except ImportError:
            logger.info("spaCy not available, falling back to transformers")
            return _run_transformers(text, model_name)


def _run_spacy(text, model_name):
    m = model_name or "en_core_web_sm"
    entities = extract_entities_spacy(text, model_name=m, target_labels=TARGET_LABELS)
    return sorted(entities, key=lambda e: e.start)


def _run_transformers(text, model_name):
    m = model_name or "dslim/bert-base-NER"
    entities = extract_entities_transformers(text, model_name=m, target_labels=TARGET_LABELS)
    return sorted(entities, key=lambda e: e.start)


def group_entities_by_label(entities: List[Entity]) -> Dict[str, List[str]]:
    """
    Group entity texts by their label for easy display.

    Returns:
        Dict mapping label → list of unique entity text strings.
    """
    groups: Dict[str, List[str]] = {}
    for ent in entities:
        groups.setdefault(ent.label, [])
        if ent.text not in groups[ent.label]:
            groups[ent.label].append(ent.text)
    return groups


# -------------------------------------------------------------------
# Quick test
# -------------------------------------------------------------------
if __name__ == "__main__":
    sample_text = """
    This Agreement is entered into on January 15, 2024, between John Smith
    (the "Obligor") of New York, and Apex Financial Corporation (the "Lender"),
    incorporated in Delaware.  The Lender agrees to loan $5,000,000 to the Obligor.
    The loan shall mature on December 31, 2026.  This Agreement is governed by the
    laws of the State of New York.
    """
    entities = extract_entities(sample_text, backend="auto")
    grouped = group_entities_by_label(entities)
    print("\n=== EXTRACTED ENTITIES ===")
    for label, texts in grouped.items():
        print(f"  {label:10s}: {texts}")
