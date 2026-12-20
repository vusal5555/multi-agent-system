import asyncio

from langgraph.graph import END, START, StateGraph

from agentic_rag.agents.planner import planner_node
from agentic_rag.agents.researcher import researcher_node
from agentic_rag.agents.synthesizer import synthesizer_node
from agentic_rag.schemas.schemas import ResearchReport
from agentic_rag.state import State


def router_node(state: State) -> str:

    if not state["tasks"]:
        return "insufficient_input"
    else:
        return "researcher"


def insufficient_input_node(state: State) -> dict[str, ResearchReport]:
    print("Insufficient Input Agent called")
    return {
        "research_report": ResearchReport(
            question=state["question"],
            executive_summary="Question is too vague or unrelated to market research",
            key_findings=[],
            limitations=["Question is too vague or unrelated to market research"],
            recommendations=[],
        )
    }


def build_graph():

    graph = StateGraph(State)

    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("insufficient_input", insufficient_input_node)

    graph.add_edge(START, "planner")
    graph.add_conditional_edges(
        "planner",
        router_node,
        {
            "researcher": "researcher",
            "insufficient_input": "insufficient_input",
        },
    )
    graph.add_edge("insufficient_input", END)
    graph.add_edge("researcher", "synthesizer")
    graph.add_edge("synthesizer", END)

    return graph


graph = build_graph()

agent = graph.compile()


async def main():
    result = await agent.ainvoke({"question": "How do I cook pasta carbonara?"})

    print(result["research_report"].model_dump_json(indent=4))


if __name__ == "__main__":
    asyncio.run(main())
