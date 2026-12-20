from typing import TypedDict

from agentic_rag.schemas.schemas import ResearchReport, ResearchResult


class State(TypedDict):
    question: str
    tasks: list[str]
    research_results: list[ResearchResult]
    research_report: ResearchReport
