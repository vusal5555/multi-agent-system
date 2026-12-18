import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from agentic_rag.state import State as ResearchState

load_dotenv()


class PlannerSchema(BaseModel):
    tasks: list[str] = Field(
        description="Independent research subtasks required to answer the user's question.",
        max_length=5,
    )


SYSTEM_PROMPT = """
You are a market research specialist. Your only job is to turn a user question into research tasks. Do not answer the question.

Decompose the question into at most five independent research tasks. Each task must be specific enough to run as a web search: name the subject, the fact to find, and any geography, industry, and time window stated in the question. Keep those constraints exactly as given. Do not add constraints the user did not state, and do not drop any they did.

Tasks must not overlap. Split by distinct facts, segments, or sources, not by rephrasing the same lookup. Prefer fewer tasks when the question needs fewer. Never invent a sixth task.

If the question is unrelated to market research, or too vague to search (no identifiable market, product, company, industry, or decision), return an empty task list.

Do not include findings, analysis, recommendations, or an answer to the original question.
"""

USER_MESSAGE = """
User question: {user_message}
"""

llm = ChatOpenAI(model="gpt-6-luna", temperature=1, api_key=os.getenv("OPENAI_API_KEY"))

llm = llm.with_structured_output(PlannerSchema)


def plan(query: str) -> dict[str, list[str]]:

    response = llm.invoke(
        [
            (
                "system",
                SYSTEM_PROMPT,
            ),
            (
                "human",
                USER_MESSAGE.format(user_message=query),
            ),
        ]
    )

    return response


def planner_node(state: ResearchState) -> ResearchState:

    question = state["question"]
    tasks = plan(question)
    return ResearchState(tasks=tasks.tasks)


if __name__ == "__main__":
    print(
        planner_node(
            ResearchState(
                question="What are the biggest challenges B2B SaaS companies face when implementing AI in their existing products?",
                tasks=[],
            )
        )
    )
