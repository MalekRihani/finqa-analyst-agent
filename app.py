"""FastAPI service: POST /ask {"report_id": "...", "question": "..."}"""
import sys
sys.path.insert(0, "src")
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from report import load
from agent import ask

REPORTS = {r.uid: r for split in ("dev", "test") for r in load(split)}
app = FastAPI(title="FinQA Analyst Agent")


class Query(BaseModel):
    report_id: str
    question: str


@app.get("/reports")
def reports(limit: int = 20):
    return [{"id": k, "file": v.filename, "example_question": v.question} for k, v in list(REPORTS.items())[:limit]]


@app.post("/ask")
def ask_endpoint(q: Query):
    if q.report_id not in REPORTS:
        raise HTTPException(404, "unknown report_id (see GET /reports)")
    res = ask(REPORTS[q.report_id], q.question)
    return {k: res[k] for k in ("answer", "program", "evidence", "text")}
