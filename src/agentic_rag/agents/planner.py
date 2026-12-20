import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from agentic_rag.schemas.schemas import PlannerSchema
from agentic_rag.state import State

load_dotenv()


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


def plan(query: str) -> PlannerSchema:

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


def planner_node(state: State):
    print("Planning Agent called")
    question = state["question"]
    research_plan = plan(question)
    return {
        "tasks": research_plan.tasks,
    }
