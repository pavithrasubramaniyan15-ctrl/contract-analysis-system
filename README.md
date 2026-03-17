# 📄 Contract Analysis System (NLP + OCR)

> Inspired by JPMorgan's COIN contract intelligence system — a Python pipeline that reads scanned legal contracts, extracts text via OCR, and identifies key entities and clauses using NLP transformer models.

---

## 🗂️ Project Structure

```
contract-analysis-system/
│
├── data/
│   └── sample_contracts/
│       └── sample_loan_agreement.txt    ← Sample contract for testing
│
├── models/                              ← (Downloaded models cached here)
│
├── src/
│   ├── __init__.py
│   ├── ocr_extractor.py     ← OCR: PDF/image → raw text
│   ├── preprocess.py        ← Legal text cleaning & normalisation
│   ├── ner_model.py         ← NER: entity extraction (spaCy / HuggingFace)
│   └── contract_parser.py  ← Orchestrator + rule-based field extractor
│
├── app/
│   └── app.py               ← Streamlit dashboard
│
├── scripts/
│   └── setup_check.py       ← Verify installation is complete
│
├── run_pipeline.py           ← CLI entry point
├── requirements.txt
└── README.md
```

---

## ✨ Features

| Feature | Details |
|---------|---------|
| **OCR** | Extracts text from scanned PDFs and images using Tesseract + pdf2image |
| **NER** | Identifies `PERSON`, `ORG`, `DATE`, `MONEY`, `GPE`, `LAW` entities |
| **Structured Extraction** | Rule-based detection of obligor, lender, contract value, maturity date, governing law |
| **Clause Detection** | Splits contracts into numbered Article / Section / Clause blocks |
| **Two NER Backends** | spaCy (fast, offline) or HuggingFace Transformers (higher accuracy) |
| **Streamlit Dashboard** | Upload a contract → view results in an interactive UI |
| **CLI Pipeline** | Run the full pipeline from the command line |

---

## 🖥️ System Requirements

### Operating System
- Windows 10/11, macOS 12+, or Ubuntu 20.04+

### External Dependencies (must be installed separately)

#### 1. Tesseract OCR Engine
- **Windows:** Download installer from https://github.com/UB-Mannheim/tesseract/wiki  
  After install, ensure `tesseract` is on your PATH or set in `ocr_extractor.py`
- **macOS:** `brew install tesseract`
- **Ubuntu/Debian:** `sudo apt install tesseract-ocr`

#### 2. Poppler (for PDF support)
- **Windows:** Download from https://github.com/oschwartz10612/poppler-windows/releases  
  Add the `bin/` folder to your system PATH
- **macOS:** `brew install poppler`
- **Ubuntu/Debian:** `sudo apt install poppler-utils`

---

## ⚙️ Installation (VS Code)

### Step 1 — Clone or unzip the project
```bash
# Open the project folder in VS Code
cd contract-analysis-system
```

### Step 2 — Create a virtual environment (recommended)
Open the VS Code terminal (`Ctrl+`` `) and run:

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install Python dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Download the spaCy English model
```bash
python -m spacy download en_core_web_sm
```

### Step 5 — Verify everything is installed
```bash
python scripts/setup_check.py
```
All items should show ✅ PASS.

---

## 🚀 How to Run

### Option A — Streamlit Dashboard (recommended)
```bash
streamlit run app/app.py
```
Open your browser to **http://localhost:8501**

- Check **"Use built-in demo contract"** and click **Analyse Contract** for an instant demo
- Or upload your own PDF / image contract

### Option B — Command-Line Pipeline
```bash
# Run on the built-in demo contract
python run_pipeline.py --demo

# Analyse a specific file (PDF or image)
python run_pipeline.py data/sample_contracts/sample_loan_agreement.txt

# Use HuggingFace Transformers backend
python run_pipeline.py my_contract.pdf --backend transformers

# Export results as JSON
python run_pipeline.py my_contract.pdf --json --output result.json
```

### Option C — Use individual modules in code
```python
from src.ocr_extractor import extract_text
from src.preprocess import preprocess_legal_text
from src.ner_model import extract_entities, group_entities_by_label

raw = extract_text("my_contract.pdf")
clean = preprocess_legal_text(raw)
entities = extract_entities(clean)
grouped = group_entities_by_label(entities)
print(grouped)
```

---

## 🤖 NER Backends

### spaCy (default, fast)
- Model: `en_core_web_sm` (or `en_core_web_lg` for higher accuracy)
- Install: `python -m spacy download en_core_web_sm`
- Pros: Fast, works offline, low memory usage
- Cons: Lower accuracy on domain-specific legal text

### HuggingFace Transformers
- Model: `dslim/bert-base-NER` (downloaded automatically on first run)
- Pros: Higher NER accuracy, BERT-based contextual understanding
- Cons: Requires internet on first run, ~400MB download, more RAM
- Switch to it with: `--backend transformers`

---

## 📊 Entity Types Extracted

| Label | Description | Example |
|-------|-------------|---------|
| `PERSON` | Individual names | `Jane Doe`, `Robert Johnson` |
| `ORG` | Organisation names | `First National Bank`, `Acme Corp.` |
| `DATE` | Date mentions | `January 15, 2024`, `December 31, 2027` |
| `MONEY` | Monetary amounts | `$10,000,000.00`, `Five Million Dollars` |
| `GPE` | Countries, states, cities | `New York`, `Delaware` |
| `LAW` | Legal references | `New York Commercial Code` |

---

## 📁 Sample Data

A sample loan agreement is included at:
```
data/sample_contracts/sample_loan_agreement.txt
```

To use real scanned contracts, place PDF or image files in the `data/sample_contracts/` directory and run the pipeline on them.

---

## 🔧 Configuration

| Setting | Where to Change | Default |
|---------|----------------|---------|
| Tesseract path | `src/ocr_extractor.py` line 30 | System PATH |
| OCR DPI | `--dpi` flag or Streamlit slider | 300 |
| NER backend | `--backend` flag or Streamlit dropdown | auto |
| spaCy model | `src/ner_model.py` → `_load_spacy_model()` | `en_core_web_sm` |
| HuggingFace model | `src/ner_model.py` → `extract_entities_transformers()` | `dslim/bert-base-NER` |

---

## 🏗️ Architecture

```
Contract File (PDF / Image)
        │
        ▼
 ┌─────────────────┐
 │  OCR Extractor  │  pytesseract + pdf2image
 └────────┬────────┘
          │ raw text
          ▼
 ┌─────────────────┐
 │  Preprocessor   │  unicode normalise, noise removal,
 └────────┬────────┘  legal abbreviation expansion
          │ clean text
          ▼
 ┌─────────────────┐
 │   NER Model     │  spaCy OR HuggingFace Transformers
 └────────┬────────┘
          │ Entity objects
          ▼
 ┌─────────────────┐
 │ Contract Parser │  rule-based structured field extraction
 └────────┬────────┘  + clause splitting
          │
          ▼
   ContractAnalysis
   (entities, fields,
    clauses, raw/clean text)
          │
     ┌────┴─────┐
     │          │
  Streamlit   JSON /
  Dashboard   CLI output
```

---

## 📝 License

MIT — free to use for educational and commercial purposes.
