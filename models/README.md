# models/

This directory is used to cache downloaded NLP models.

## spaCy models
spaCy stores its models in the Python environment by default.
To download: `python -m spacy download en_core_web_sm`

## HuggingFace models
HuggingFace Transformers automatically downloads and caches models
to `~/.cache/huggingface/` on first use.

To pre-download the default NER model:
```python
from transformers import pipeline
pipeline("ner", model="dslim/bert-base-NER")
```
