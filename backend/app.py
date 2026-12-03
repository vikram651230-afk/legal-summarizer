import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from rouge_score import rouge_scorer

from summarizer import LegalSummarizer, DEFAULT_COMPRESSION, MODEL_NAME

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading model (first run downloads ~1.6 GB)...")
    state["engine"] = LegalSummarizer()
    print("Model ready on", state["engine"].device)
    yield
    state.clear()


app = FastAPI(title="Legal Document Summarizer", lifespan=lifespan)


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=20)
    compression: float = Field(DEFAULT_COMPRESSION, ge=0.1, le=0.6)
    reference: Optional[str] = None  # optional human summary for ROUGE


@app.get("/api/health")
def health():
    eng = state.get("engine")
    return {"status": "ok" if eng else "loading", "model": MODEL_NAME,
            "device": eng.device if eng else None}


@app.post("/api/summarize")
def summarize(req: SummarizeRequest):
    eng = state.get("engine")
    if not eng:
        raise HTTPException(503, "Model is still loading.")
    result = eng.summarize(req.text, req.compression)
    if req.reference and req.reference.strip():
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        s = scorer.score(req.reference, result["summary"])
        result["rouge"] = {k: round(v.fmeasure, 4) for k, v in s.items()}
    return result


@app.post("/api/extract")
async def extract(file: UploadFile = File(...)):
    """Turn an uploaded .txt or .pdf into plain text for the editor."""
    data = await file.read()
    name = (file.filename or "").lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
    elif name.endswith(".txt"):
        text = data.decode("utf-8", errors="ignore")
    else:
        raise HTTPException(400, "Only .txt and .pdf files are supported.")
    if not text.strip():
        raise HTTPException(422, "No extractable text found (scanned PDF?).")
    return {"filename": file.filename, "text": text}


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")
