import asyncio
import json
import queue
import threading
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agents import run_pipeline_steps, sample_questions
from benchmark import BENCHMARK, find_case, resolve_case
from schema_meta import introspect_schema

app = FastAPI(title="Spider2-Lite Text-to-SQL")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    instance_id: Optional[str] = None
    question: Optional[str] = None
    max_refinements: int = Field(default=6, ge=0, le=8)


def send_event(event_type: str, data: dict) -> str:
    return f"data: {json.dumps({'type': event_type, **data})}\n\n"


def _resolve_request(req: QueryRequest) -> dict:
    if req.instance_id:
        case = find_case(req.instance_id)
        if case is not None:
            return case
    if req.question:
        try:
            return resolve_case(question=req.question)
        except ValueError:
            pass
    raise HTTPException(status_code=404, detail="Question must match a Spider2-Lite benchmark case")


async def pipeline_stream(instance_id: str, question: str, max_refinements: int):
    event_queue: "queue.Queue[dict | object]" = queue.Queue()
    sentinel = object()

    def worker() -> None:
        try:
            for event in run_pipeline_steps(instance_id=instance_id, question=question, max_refinements=max_refinements):
                event_queue.put(event)
        except Exception as exc:
            event_queue.put(
                {
                    "type": "result",
                    "success": False,
                    "instance_id": instance_id,
                    "db": "",
                    "final_sql": "",
                    "refinement_count": 0,
                    "error": str(exc),
                }
            )
        finally:
            event_queue.put(sentinel)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    while True:
        event = await asyncio.to_thread(event_queue.get)
        if event is sentinel:
            break
        yield send_event(event["type"], {k: v for k, v in event.items() if k != "type"})


@app.post("/query/stream")
async def query_stream(req: QueryRequest):
    case = _resolve_request(req)
    return StreamingResponse(
        pipeline_stream(case["instance_id"], case["question"], req.max_refinements),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/schema")
def get_schema(instance_id: Optional[str] = None, question: Optional[str] = None):
    if instance_id or question:
        case = _resolve_request(QueryRequest(instance_id=instance_id, question=question))
        return {
            "instance_id": case["instance_id"],
            "db": case["db"],
            "question": case["question"],
            "schema": introspect_schema(case["db_path"]),
        }

    return {
        "benchmark_count": len(BENCHMARK),
        "sample_cases": sample_questions()["questions"],
    }


@app.get("/health")
def health():
    return {"status": "ok", "benchmark_count": len(BENCHMARK)}


@app.get("/sample-questions")
def sample_questions_endpoint():
    return sample_questions()
