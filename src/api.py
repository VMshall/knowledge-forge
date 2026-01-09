from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from src.forge import add_document, list_documents, ask
from typing import List
import traceback

app = FastAPI(title="Knowledge Forge")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class AddDocRequest(BaseModel):
    title: str
    content: str
    tags: List[str] = []


class AskRequest(BaseModel):
    question: str


@app.post("/add")
async def add_doc(req: AddDocRequest):
    try:
        doc_id = add_document(req.title, req.content, req.tags)
        return {"doc_id": doc_id, "message": "Document indexed successfully"}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/ask")
async def ask_question(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question required")
    try:
        return ask(req.question)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, str(e))


@app.get("/docs")
def get_docs():
    return {"documents": list_documents()}


@app.get("/health")
def health():
    return {"status": "ok"}


app.mount("/", StaticFiles(directory="frontend", html=True), name="static")
