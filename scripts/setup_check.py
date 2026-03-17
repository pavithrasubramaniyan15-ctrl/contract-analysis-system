#!/usr/bin/env python3
"""
setup_check.py
--------------
Run this after `pip install -r requirements.txt` to verify that
all system and Python dependencies are correctly installed.

Usage:
    python scripts/setup_check.py
"""

import sys
import subprocess

CHECKS = []


def check(name, fn):
    try:
        fn()
        CHECKS.append((name, True, ""))
    except Exception as e:
        CHECKS.append((name, False, str(e)))


# ── Python version ────────────────────────────────────────────────────
check("Python >= 3.9", lambda: (
    (_ := sys.version_info) and
    (_ >= (3, 9) or (_ for _ in ()).throw(RuntimeError(f"Got {sys.version}")))
))

# ── Tesseract binary ──────────────────────────────────────────────────
def _check_tesseract():
    result = subprocess.run(
        ["tesseract", "--version"], capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError("tesseract binary not found on PATH")

check("Tesseract binary", _check_tesseract)

# ── poppler (for pdf2image) ───────────────────────────────────────────
def _check_poppler():
    result = subprocess.run(
        ["pdftoppm", "-v"], capture_output=True, text=True
    )
    if result.returncode not in (0, 1):
        raise RuntimeError("poppler/pdftoppm not found on PATH")

check("Poppler (pdf2image)", _check_poppler)

# ── Python packages ───────────────────────────────────────────────────
PACKAGES = [
    ("pytesseract", "pytesseract"),
    ("pdf2image",   "pdf2image"),
    ("PIL (Pillow)", "PIL"),
    ("spaCy",       "spacy"),
    ("transformers","transformers"),
    ("torch",       "torch"),
    ("streamlit",   "streamlit"),
]

for display, module in PACKAGES:
    check(f"Python: {display}", lambda m=module: __import__(m))

# ── spaCy English model ───────────────────────────────────────────────
def _check_spacy_model():
    import spacy
    spacy.load("en_core_web_sm")

check("spaCy model: en_core_web_sm", _check_spacy_model)

# ── Print results ─────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  SETUP CHECK RESULTS")
print("=" * 55)

all_passed = True
for name, passed, error in CHECKS:
    status = "✅ PASS" if passed else "❌ FAIL"
    print(f"  {status}  {name}")
    if not passed:
        print(f"         └─ {error}")
        all_passed = False

print("=" * 55)
if all_passed:
    print("  🎉 All checks passed! The system is ready.")
else:
    print("  ⚠️  Some checks failed. See INSTALL section in README.md.")
print("=" * 55 + "\n")
