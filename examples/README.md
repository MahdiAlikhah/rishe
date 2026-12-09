# Examples

Run any example with the package installed (or with `PYTHONPATH=python` after
building the extension):

```bash
python examples/basic.py
python examples/informal_cleanup.py   # messy informal text -> formal tokens and lemmas
python examples/masking_keywords.py   # search/RAG prep: mask PII, extract keywords
python examples/embeddings.py         # search/RAG similarity; needs the rishe-embed-fa-300-v2 pack
python examples/ner.py                # needs: rishe hub pull ner-compact
```
