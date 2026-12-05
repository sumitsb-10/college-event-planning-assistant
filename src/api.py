import asyncio
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langgraph.graph import END, START, StateGraph

from agents import run_crew
from app import retrieve_evidence
from a2a_client import ask_policy_reviewer


DATA_FOLDER = Path(__file__).resolve().parent.parent / "data"
DECISIONS_FOLDER = DATA_FOLDER / "decisions"


class EventState(TypedDict):
    event_request: str
    evidence: str
    proposal: str
    remote_review: str
    status: str


class ProposalRequest(BaseModel):
    event_request: str = Field(min_length=5)


def retrieve_node(state: EventState) -> dict:
    return {"evidence": retrieve_evidence(state["event_request"])}


def choose_route(state: EventState) -> str:
    return "review" if state["evidence"] else "escalate"


def crew_node(state: EventState) -> dict:
    proposal = run_crew(state["event_request"], state["evidence"])
    return {"proposal": proposal}


def a2a_policy_node(state: EventState) -> dict:
    message = (
        f"Event request:\n{state['event_request']}\n\n"
        f"Proposal:\n{state['proposal']}\n\n"
        f"Retrieved evidence:\n{state['evidence']}"
    )
    try:
        review = asyncio.run(ask_policy_reviewer(message))
        status = "pending_faculty_approval"
    except Exception as exc:
        # Keep a useful record if the separate specialist process is offline.
        review = f"A2A reviewer unavailable ({type(exc).__name__}); faculty review required."
        status = "needs_faculty_review"
    return {"remote_review": review, "status": status}


def escalate_node(state: EventState) -> dict:
    return {
        "proposal": "No matching evidence found. Faculty review is required.",
        "remote_review": "",
        "status": "needs_faculty_review",
    }


workflow = StateGraph(EventState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("crew_review", crew_node)
workflow.add_node("a2a_policy_review", a2a_policy_node)
workflow.add_node("escalate", escalate_node)

workflow.add_edge(START, "retrieve")
workflow.add_conditional_edges(
    "retrieve",
    choose_route,
    {
        "review": "crew_review",
        "escalate": "escalate",
    },
)
workflow.add_edge("crew_review", "a2a_policy_review")
workflow.add_edge("a2a_policy_review", END)
workflow.add_edge("escalate", END)

event_workflow = workflow.compile()
api = FastAPI(title="College Event Planning Assistant")


@api.post("/proposals")
def create_proposal(request: ProposalRequest) -> dict:
    result = event_workflow.invoke(
        {
            "event_request": request.event_request,
            "evidence": "",
            "proposal": "",
            "remote_review": "",
            "status": "",
        }
    )

    record = {
        "request_id": str(uuid.uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "event_request": request.event_request,
        "evidence": result["evidence"],
        "proposal": result["proposal"],
        "remote_review": result["remote_review"],
        "status": result["status"],
    }

    DECISIONS_FOLDER.mkdir(parents=True, exist_ok=True)
    file_path = DECISIONS_FOLDER / f"{record['request_id']}.json"
    file_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


@api.get("/health")
def health() -> dict:
    return {"ok": True, "service": "college-event-assistant"}


def load_record(request_id: str) -> tuple[dict, Path]:
    # UUID validation prevents callers from using this endpoint to read arbitrary files.
    try:
        safe_id = str(uuid.UUID(request_id))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="request_id must be a UUID") from exc
    path = DECISIONS_FOLDER / f"{safe_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Proposal not found")
    return json.loads(path.read_text(encoding="utf-8")), path


@api.get("/proposals/{request_id}")
def get_proposal(request_id: str) -> dict:
    record, _ = load_record(request_id)
    return record


class FacultyDecision(BaseModel):
    decision: str = Field(pattern="^(approve|reject)$")
    reviewer: str = Field(min_length=2, max_length=200)
    note: str = Field(default="", max_length=2000)


@api.post("/proposals/{request_id}/decision")
def record_decision(request_id: str, decision: FacultyDecision) -> dict:
    record, path = load_record(request_id)
    if record.get("status") not in {"pending_faculty_approval", "needs_faculty_review"}:
        raise HTTPException(status_code=409, detail="This proposal already has a final decision")

    record["status"] = "approved" if decision.decision == "approve" else "rejected"
    record["faculty_decision"] = {
        "decision": decision.decision,
        "reviewer": decision.reviewer,
        "note": decision.note,
        "decided_at": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
