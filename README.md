# knowledge-forge

Knowledge Forge — BM25-powered Q&A knowledge base from pasted documents, no external embedding API needed

## Setup
```bash
cp .env.example .env  # add ANTHROPIC_API_KEY
pip install -r requirements.txt
uvicorn src.api:app --reload
```
