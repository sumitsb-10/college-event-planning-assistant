import asyncio

from dotenv import load_dotenv
load_dotenv()

from starlette.applications import Starlette
import uvicorn

from a2a.helpers import new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks.inmemory_task_store import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentProvider,
    AgentSkill,
    Role,
)


def review_policy(request_text: str) -> str:
    from crewai import Agent, Crew, LLM, Process, Task

    model = LLM(model="gemini/gemini-3.6-flash")
    reviewer = Agent(
        role="Remote College Policy Reviewer",
        goal="Check the proposal against the supplied event and venue evidence.",
        backstory=(
            "You are a careful policy specialist. Cite the source section or page. "
            "Flag missing evidence and conflicts for faculty review."
        ),
        llm=model,
        verbose=True,
    )

    task = Task(
        description=(
            "Review this event request, proposal, and retrieved evidence. "
            "Use only the supplied evidence. Check venue capacity, safety, "
            "deadlines, and required approvals. Cite the source and section/page. "
            "If evidence is missing or conflicts, say NEEDS FACULTY REVIEW.\n\n"
            "{request_text}"
        ),
        expected_output="A policy review with citations, conflicts, and faculty questions.",
        agent=reviewer,
    )

    crew = Crew(
        agents=[reviewer],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )
    return str(crew.kickoff(inputs={"request_text": request_text}))


class PolicyReviewerExecutor(AgentExecutor):
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        request_text = context.get_user_input()
        review = await asyncio.to_thread(review_policy, request_text)
        await event_queue.enqueue_event(
            new_text_message(review, role=Role.ROLE_AGENT)
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        return


agent_card = AgentCard(
    name="Remote Policy Reviewer",
    description="Checks college event proposals against supplied rules and evidence.",
    version="1.0.0",
    provider=AgentProvider(
        organization="College Event Planning Assistant",
        url="http://127.0.0.1:41241",
    ),
    capabilities=AgentCapabilities(
        streaming=True,
        push_notifications=False,
    ),
    default_input_modes=["text"],
    default_output_modes=["text"],
    supported_interfaces=[
        AgentInterface(
            protocol_binding="JSONRPC",
            protocol_version="1.0",
            url="http://127.0.0.1:41241/a2a/jsonrpc",
        )
    ],
    skills=[
        AgentSkill(
            id="policy_review",
            name="College Event Policy Review",
            description="Reviews event proposals for policy and venue conflicts.",
            tags=["college", "event", "policy"],
            examples=["Review this event proposal against the venue rules."],
            input_modes=["text"],
            output_modes=["text"],
        )
    ],
)

handler = DefaultRequestHandler(
    agent_executor=PolicyReviewerExecutor(),
    task_store=InMemoryTaskStore(),
    agent_card=agent_card,
)

app = Starlette(
    routes=[
        *create_agent_card_routes(agent_card=agent_card),
        *create_jsonrpc_routes(
            request_handler=handler,
            rpc_url="/a2a/jsonrpc",
        ),
    ]
)


if __name__ == "__main__":
    print("A2A Policy Reviewer listening at http://127.0.0.1:41241")
    uvicorn.run(app, host="127.0.0.1", port=41241)
