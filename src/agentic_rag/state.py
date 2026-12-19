from typing import TypedDict, Annotated

from agentic_rag.agents.researcher import ResearchResult


class State(TypedDict):
    question: str
    tasks: list[str]
    research_results: Annotated[list[ResearchResult]]
