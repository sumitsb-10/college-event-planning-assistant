from pathlib import Path
import re
from typing import TypedDict

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langgraph.graph import END, START, StateGraph

from agents import run_crew


DATA_FOLDER = Path(__file__).resolve().parent.parent / "data"


class EventState(TypedDict):
    event_request: str
    evidence: str
    proposal: str
    approval: str


def retrieve_evidence(query: str) -> str:
    passages = []
    citations = []

    for path in sorted(DATA_FOLDER.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() in {".md", ".txt", ".markdown"}:
            section = "Introduction"
            lines = []

            for line in path.read_text(encoding="utf-8").splitlines():
                heading = re.match(r"^#{1,6}\s+(.+)$", line)

                if heading:
                    text = " ".join(lines).strip()
                    if text:
                        passages.append(text)
                        citations.append(
                            f"{path.relative_to(DATA_FOLDER)} - {section}"
                        )
                    section = heading.group(1)
                    lines = []
                else:
                    lines.append(line)

            text = " ".join(lines).strip()
            if text:
                passages.append(text)
                citations.append(
                    f"{path.relative_to(DATA_FOLDER)} - {section}"
                )

        elif path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))

            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    passages.append(text)
                    citations.append(
                        f"{path.relative_to(DATA_FOLDER)} - Page {page_number}"
                    )

    if not passages:
        return ""

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        document_vectors = vectorizer.fit_transform(passages)
        query_vector = vectorizer.transform([query])
        scores = cosine_similarity(query_vector, document_vectors).flatten()
    except ValueError:
        return ""

    matches = [i for i in scores.argsort()[::-1] if scores[i] > 0][:3]

    return "\n\n".join(
        f"[{citations[i]}]\n{passages[i]}" for i in matches
    )


def retrieve_node(state: EventState) -> dict:
    evidence = retrieve_evidence(state["event_request"])
    return {"evidence": evidence}


def route_after_retrieval(state: EventState) -> str:
    if state["evidence"]:
        return "has_evidence"
    return "no_evidence"


def crew_node(state: EventState) -> dict:
    proposal = run_crew(state["event_request"], state["evidence"])
    return {"proposal": proposal}


def escalate_node(state: EventState) -> dict:
    message = (
        "Faculty review required: no matching evidence was found. "
        "Add relevant official documents or ask the faculty coordinator."
    )
    return {"proposal": message, "approval": "needs faculty review"}


def faculty_approval_node(state: EventState) -> dict:
    print("\n--- Proposal for faculty review ---")
    print(state["proposal"])

    while True:
        decision = input("\nFaculty decision (approve/reject): ").strip().lower()
        if decision in {"approve", "reject"}:
            return {"approval": decision}


workflow = StateGraph(EventState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("crew_review", crew_node)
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
workflow.add_edge("crew_review", "faculty_approval")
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
            "approval": "",
        }
    )

    print("\nFinal status:", result["approval"])