"""
ocr_extractor.py
----------------
Handles OCR (Optical Character Recognition) extraction from:
  - Scanned PDF files (converted to images first via pdf2image)
  - Direct image files (PNG, JPG, TIFF)

Uses pytesseract as the OCR engine with Tesseract as the backend.
"""

import os
import logging
from pathlib import Path
from typing import Union

import pytesseract
from PIL import Image

# pdf2image converts PDF pages into PIL Image objects
try:
    from pdf2image import convert_from_path
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    logging.warning("pdf2image not installed. PDF support disabled.")

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# -------------------------------------------------------------------
# Optional: set tesseract path explicitly if not on system PATH
# Uncomment and edit the line below if needed (Windows example):
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# -------------------------------------------------------------------

# Tesseract configuration for legal/contract documents:
#   --oem 3  → LSTM + legacy engine (best accuracy)
#   --psm 6  → Assume a single uniform block of text
TESSERACT_CONFIG = "--oem 3 --psm 6"


def extract_text_from_image(image_path: Union[str, Path]) -> str:
    """
    Extract text from a single image file using pytesseract.

    Args:
        image_path: Path to the image file (PNG, JPG, TIFF, BMP, etc.)

    Returns:
        Extracted text as a string.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    logger.info(f"Extracting text from image: {image_path.name}")

    # Open image and run OCR
    img = Image.open(image_path)
    text = pytesseract.image_to_string(img, config=TESSERACT_CONFIG)

    logger.info(f"Extracted {len(text)} characters from {image_path.name}")
    return text


def extract_text_from_pdf(pdf_path: Union[str, Path], dpi: int = 300) -> str:
    """
    Extract text from a scanned PDF by:
      1. Converting each page to an image (at specified DPI).
      2. Running OCR on each page image.
      3. Concatenating all pages into one text block.

    Args:
        pdf_path: Path to the PDF file.
        dpi:      Resolution for image conversion (higher = better quality, slower).

    Returns:
        Full extracted text across all pages.
    """
    if not PDF_SUPPORT:
        raise ImportError("pdf2image is required for PDF processing. Run: pip install pdf2image")

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    logger.info(f"Converting PDF to images: {pdf_path.name} (DPI={dpi})")

    # Convert all PDF pages to PIL images
    pages = convert_from_path(str(pdf_path), dpi=dpi)
    logger.info(f"Found {len(pages)} page(s) in {pdf_path.name}")

    all_text = []
    for page_num, page_image in enumerate(pages, start=1):
        logger.info(f"  OCR processing page {page_num}/{len(pages)} ...")
        page_text = pytesseract.image_to_string(page_image, config=TESSERACT_CONFIG)
        all_text.append(f"--- Page {page_num} ---\n{page_text}")

    full_text = "\n\n".join(all_text)
    logger.info(f"Total extracted characters: {len(full_text)}")
    return full_text


def extract_text(file_path: Union[str, Path], dpi: int = 300) -> str:
    """
    Unified entry point: auto-detects file type and routes to the
    appropriate extraction function.

    Supported formats: .pdf, .png, .jpg, .jpeg, .tiff, .tif, .bmp

    Args:
        file_path: Path to the contract file.
        dpi:       DPI for PDF-to-image conversion (ignored for image files).

    Returns:
        Extracted text string.
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return extract_text_from_pdf(file_path, dpi=dpi)
    elif suffix in {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}:
        return extract_text_from_image(file_path)
    else:
        raise ValueError(
            f"Unsupported file format: '{suffix}'. "
            "Supported: .pdf, .png, .jpg, .jpeg, .tiff, .tif, .bmp"
        )


# -------------------------------------------------------------------
# Quick test — run this file directly to verify OCR is working
# -------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python ocr_extractor.py <path_to_contract_file>")
        sys.exit(1)

    raw_text = extract_text(sys.argv[1])
    print("\n=== EXTRACTED TEXT (first 500 chars) ===")
    print(raw_text[:500])
