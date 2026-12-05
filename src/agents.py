from dotenv import load_dotenv

load_dotenv()

def run_crew(event_request: str, evidence: str) -> str:
    # CrewAI is imported only when a proposal is actually requested. This keeps
    # simple RAG and health checks quick and makes startup failures easier to see.
    from crewai import Agent, Crew, LLM, Process, Task

    llm = LLM(model="gemini/gemini-3.6-flash")
    planner = Agent(
        role="College Event Planner",
        goal="Draft a practical event proposal grounded in the supplied evidence.",
        backstory="You plan safe, feasible college events and cite the source for each factual choice.",
        llm=llm,
        verbose=False,
    )

    budget_reviewer = Agent(
        role="Budget Reviewer",
        goal="Check every proposed cost, calculation, and budget limit.",
        backstory="You use only costs present in the supplied evidence. You flag missing prices and overspending.",
        llm=llm,
        verbose=False,
    )

    policy_reviewer = Agent(
        role="Policy Reviewer",
        goal="Check the proposal against event and venue rules.",
        backstory="You identify rule conflicts, missing evidence, and items that need faculty review.",
        llm=llm,
        verbose=False,
    )

    planning_task = Task(
        description=(
            "Plan this event: {event_request}\n\n"
            "Use only this retrieved evidence:\n{evidence}\n\n"
            "Draft the proposal. Cite each factual rule, venue choice, and cost "
            "with its source and section or page. Mark unsupported details as "
            "NEEDS FACULTY REVIEW."
        ),
        expected_output="An event proposal with schedule, venue, itemized budget, and citations.",
        agent=planner,
    )

    budget_task = Task(
        description=(
            "Review the proposal and event request. Check the arithmetic and "
            "budget limit using only the supplied evidence. Explain any savings "
            "or missing prices, and cite the evidence."
        ),
        expected_output="A budget review with calculation, evidence citations, and any unresolved issues.",
        agent=budget_reviewer,
        context=[planning_task],
    )

    policy_task = Task(
        description=(
            "Review the proposal and budget review against the supplied evidence. "
            "Check venue capacity, safety rules, deadlines, and required approvals. "
            "Cite each finding. Escalate missing or conflicting evidence to faculty."
        ),
        expected_output="A policy review with citations, conflicts, and faculty questions.",
        agent=policy_reviewer,
        context=[planning_task, budget_task],
    )

    crew = Crew(
        agents=[planner, budget_reviewer, policy_reviewer],
        tasks=[planning_task, budget_task, policy_task],
        process=Process.sequential,
        verbose=False,
    )

    result = crew.kickoff(
        inputs={"event_request": event_request, "evidence": evidence}
    )

    # CrewOutput.__str__ returns only the last task's output. Preserve each
    # specialist's work so the faculty reviewer sees the proposal and checks.
    task_outputs = getattr(result, "tasks_output", [])
    if task_outputs:
        headings = ["Event Planner", "Budget Reviewer", "Policy Reviewer"]
        sections = []
        for index, task_output in enumerate(task_outputs):
            heading = headings[index] if index < len(headings) else f"Agent {index + 1}"
            sections.append(f"## {heading}\n\n{task_output.raw}")
        return "\n\n".join(sections)
    return str(result)
