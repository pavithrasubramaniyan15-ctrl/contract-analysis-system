"""
run_pipeline.py
---------------
Command-line runner for the full Contract Analysis pipeline.

Usage examples:
    # Analyse a contract file (PDF or image)
    python run_pipeline.py data/sample_contracts/sample_loan_agreement.txt

    # Use HuggingFace transformers backend
    python run_pipeline.py my_contract.pdf --backend transformers

    # Output results as JSON
    python run_pipeline.py my_contract.pdf --json

    # Save JSON output to a file
    python run_pipeline.py my_contract.pdf --json --output results.json

    # Run on the built-in demo text (no file needed)
    python run_pipeline.py --demo
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.preprocess import preprocess_legal_text
from src.ner_model import extract_entities, group_entities_by_label
from src.contract_parser import (
    analyze_contract,
    print_analysis_report,
    ContractAnalysis,
    _extract_rule_based,
    split_into_clauses,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# ── Built-in demo contract ────────────────────────────────────────────
DEMO_TEXT = """
LOAN AGREEMENT

This Loan Agreement is entered into as of January 15, 2024, between:
  Obligor: Acme Manufacturing Corporation, incorporated in Ohio ("Borrower"),
  Lender:  Pacific Capital Bank, incorporated in California ("Lender").

ARTICLE 1 — LOAN
The Lender agrees to loan $7,500,000.00 (Seven Million Five Hundred Thousand
Dollars) to the Borrower for working capital purposes.

ARTICLE 2 — INTEREST
The loan bears interest at 6.25% per annum.

ARTICLE 3 — MATURITY DATE
The loan matures on June 30, 2028.

ARTICLE 4 — GOVERNING LAW
This agreement is governed by the laws of the State of California.

Signed by:
  Alice Chen, CEO — Acme Manufacturing Corporation
  Michael Torres, VP Lending — Pacific Capital Bank
"""


def main():
    parser = argparse.ArgumentParser(
        description="Contract Analysis System — CLI Pipeline Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "file",
        nargs="?",
        help="Path to contract file (PDF, PNG, JPG, TIFF)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run on the built-in demo contract (no file required)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "spacy", "transformers"],
        default="auto",
        help="NER backend to use (default: auto)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override default model name for the chosen backend",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI for PDF-to-image conversion (default: 300)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Output results as JSON instead of formatted report",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Save JSON output to this file path",
    )

    args = parser.parse_args()

    # ── Validate inputs ───────────────────────────────────────────────
    if not args.demo and not args.file:
        parser.error("Provide a contract file path, or use --demo for the built-in example.")

    # ── Run analysis ──────────────────────────────────────────────────
    if args.demo:
        logging.info("Running on built-in demo contract …")
        clean = preprocess_legal_text(DEMO_TEXT)
        entities = extract_entities(clean, backend=args.backend, model_name=args.model)
        grouped = group_entities_by_label(entities)
        analysis = ContractAnalysis(
            source_file="[DEMO]",
            backend_used=args.backend,
            raw_text=DEMO_TEXT,
            clean_text=clean,
            entities=entities,
            grouped_entities=grouped,
        )
        analysis.parties = list(
            set(grouped.get("PERSON", []) + grouped.get("ORG", []))
        )
        _extract_rule_based(clean, analysis)
        analysis.clauses = split_into_clauses(clean)
    else:
        file_path = Path(args.file)
        if not file_path.exists():
            logging.error(f"File not found: {file_path}")
            sys.exit(1)
        analysis = analyze_contract(
            file_path,
            backend=args.backend,
            model_name=args.model,
            ocr_dpi=args.dpi,
        )

    # ── Output ────────────────────────────────────────────────────────
    if args.output_json:
        result_dict = analysis.to_dict()
        json_str = json.dumps(result_dict, indent=2)

        if args.output:
            output_path = Path(args.output)
            output_path.write_text(json_str, encoding="utf-8")
            logging.info(f"JSON saved to: {output_path}")
        else:
            print(json_str)
    else:
        print_analysis_report(analysis)


if __name__ == "__main__":
    main()
