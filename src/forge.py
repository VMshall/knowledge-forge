import os
import re
import json
import math
from typing import List, Dict
from collections import Counter
import anthropic

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# In-memory document store
_docs: List[Dict] = []


def _tokenize(text: str) -> List[str]:
    return re.findall(r'\b[a-z]{2,}\b', text.lower())


def _bm25_score(query_terms: List[str], doc_terms: List[str], avg_dl: float, k1=1.5, b=0.75) -> float:
    dl = len(doc_terms)
    freq = Counter(doc_terms)
    score = 0.0
    for term in query_terms:
        tf = freq.get(term, 0)
        if tf == 0:
            continue
        idf = math.log((len(_docs) + 1) / (sum(1 for d in _docs if term in d["tokens"]) + 0.5))
        score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / max(avg_dl, 1)))
    return score


def add_document(title: str, content: str, tags: List[str]) -> str:
    doc_id = f"doc_{len(_docs) + 1}"
    tokens = _tokenize(content + " " + title + " " + " ".join(tags))
    _docs.append({
        "id": doc_id,
        "title": title,
        "content": content,
        "tags": tags,
        "tokens": tokens,
    })
    return doc_id


def list_documents() -> List[dict]:
    return [{"id": d["id"], "title": d["title"], "tags": d["tags"]} for d in _docs]


def ask(question: str) -> dict:
    if not _docs:
        return {"answer": "No documents indexed yet. Add documents first.", "sources": [], "confidence": "none"}

    query_terms = _tokenize(question)
    avg_dl = sum(len(d["tokens"]) for d in _docs) / len(_docs)

    scored = [
        (_bm25_score(query_terms, d["tokens"], avg_dl), d)
        for d in _docs
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    top_docs = [d for score, d in scored[:4] if score > 0]

    if not top_docs:
        top_docs = _docs[:3]  # fallback: use first 3

    context = "\n\n---\n\n".join(
        f"**{d['title']}** [Tags: {', '.join(d['tags'])}]\n{d['content'][:1500]}"
        for d in top_docs
    )

    confidence = "high" if scored[0][0] > 5 else "medium" if scored[0][0] > 1 else "low"

    prompt = f"""You are a knowledge base assistant. Answer the question using ONLY the provided documents.

Documents:
{context}

Question: {question}

Answer concisely and precisely. Cite document titles. If the answer isn't in the documents, say so."""

    response = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}],
    )

    return {
        "answer": response.content[0].text,
        "sources": [d["title"] for d in top_docs],
        "confidence": confidence,
    }
