import os
import secrets
import joblib
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from app.rag import LegalRAG

model = joblib.load("model/model.joblib")
rag = LegalRAG("data/legal_docs")
API_KEY = os.environ["ML_API_KEY"]

app = FastAPI(title="Justelligence ML & RAG API")


class CaseInput(BaseModel):
    text: str = Field(min_length=10, max_length=5000)
    include_rag: bool = True
    top_k: int = Field(default=2, ge=1, le=5)


class RagInput(BaseModel):
    query: str = Field(min_length=3, max_length=5000)
    category: str | None = None
    top_k: int = Field(default=3, ge=1, le=5)


def verify_key(x_api_key: str) -> None:
    if not secrets.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Invalid API key")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(body: CaseInput, x_api_key: str = Header(default="")):
    verify_key(x_api_key)
    probs = model.predict_proba([body.text])[0]
    best = probs.argmax()
    category = str(model.classes_[best])
    response = {
        "category": category,
        "confidence": float(probs[best]),
    }
    if body.include_rag:
        response["context"] = rag.retrieve(body.text, category=category, top_k=body.top_k)
    return response


@app.post("/rag/query")
def rag_query(body: RagInput, x_api_key: str = Header(default="")):
    verify_key(x_api_key)
    return {"results": rag.retrieve(body.query, category=body.category, top_k=body.top_k)}
