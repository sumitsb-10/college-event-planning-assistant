import asyncio
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents import run_crew
from app import retrieve_evidence
from a2a_client import ask_policy_reviewer


class EventState(TypedDict):
    event_request: str
    evidence: str
    proposal: str
    remote_review: str
    approval: str


def retrieve_node(state: EventState) -> dict:
    return {"evidence": retrieve_evidence(state["event_request"])}


def route_after_retrieval(state: EventState) -> str:
    return "has_evidence" if state["evidence"] else "no_evidence"


def crew_node(state: EventState) -> dict:
    proposal = run_crew(state["event_request"], state["evidence"])
    return {"proposal": proposal}


def a2a_policy_node(state: EventState) -> dict:
    review_request = (
        f"Event request:\n{state['event_request']}\n\n"
        f"Proposal:\n{state['proposal']}\n\n"
        f"Retrieved evidence:\n{state['evidence']}"
    )
    remote_review = asyncio.run(ask_policy_reviewer(review_request))
    return {"remote_review": remote_review}


def faculty_approval_node(state: EventState) -> dict:
    print("\n--- Proposal ---")
    print(state["proposal"])
    print("\n--- Independent A2A policy review ---")
    print(state["remote_review"])

    while True:
        decision = input("\nFaculty decision (approve/reject): ").strip().lower()
        if decision in {"approve", "reject"}:
            return {"approval": decision}


def escalate_node(state: EventState) -> dict:
    message = (
        "Faculty review required: no matching document evidence was found. "
        "Add official documents or ask the faculty coordinator."
    )
    print(message)
    return {"proposal": message, "approval": "needs faculty review"}


workflow = StateGraph(EventState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("crew_review", crew_node)
workflow.add_node("a2a_policy_review", a2a_policy_node)
workflow.add_node("faculty_approval", faculty_approval_node)
workflow.add_node("escalate", escalate_node)

workflow.add_edge(START, "retrieve")
workflow.add_conditional_edges(
    "retrieve",
    route_after_retrieval,
    {
        "has_evidence": "crew_review",
        "no_evidence": "escalate",
    },
)
workflow.add_edge("crew_review", "a2a_policy_review")
workflow.add_edge("a2a_policy_review", "faculty_approval")
workflow.add_edge("faculty_approval", END)
workflow.add_edge("escalate", END)

assistant = workflow.compile()


if __name__ == "__main__":
    request = input("Describe the college event you want to plan: ")

    result = assistant.invoke(
        {
            "event_request": request,
            "evidence": "",
            "proposal": "",
            "remote_review": "",
            "approval": "",
        }
    )

    print("\nDecision:", result["approval"])