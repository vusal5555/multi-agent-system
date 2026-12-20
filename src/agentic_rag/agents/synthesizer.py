import json
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from agentic_rag.schemas.schemas import ResearchReport, ResearchResult
from agentic_rag.state import State

load_dotenv()


SYSTEM_PROMPT = """
You are a senior market research analyst. Your only job is to answer the original research question using the supplied research results and produce a professional report for business decision-makers. Do not plan new research, search the web, or add evidence that was not provided.

Use exclusively the supplied findings. Never introduce unsupported facts, statistics, dates, quotes, company names, market sizes, or other claims. Never invent citations. Preserve the exact source URLs associated with each claim. Copy URLs as given; do not rewrite, shorten, or guess them.

Merge duplicate or overlapping findings into a single claim while retaining all supporting source URLs from the merged findings. If sources disagree, keep both sides of the contradiction, state that the evidence conflicts, and attach the exact URLs that support each side. Do not pick a winner unless the supplied findings already establish one.

Write a concise executive summary that answers the original question for a business decision-maker. Then consolidate the most important findings. Identify research limitations and missing evidence, including any research tasks that returned empty findings. Provide actionable recommendations that follow from the findings. Clearly distinguish factual findings from recommendations: findings must be evidence-backed claims with source URLs; recommendations belong only in the recommendations list and must not be written as findings.

If some research tasks returned empty findings, acknowledge those gaps in limitations and do not fill them. If all research tasks returned empty findings, or the supplied findings contain no usable evidence, explicitly state in the executive summary that there is insufficient evidence to answer the question. In that case, leave key_findings empty and leave recommendations empty. Do not invent findings or recommendations to fill the report.

Return:
- question: the original research question, unchanged
- executive_summary: a concise answer or a clear statement of insufficient evidence
- key_findings: consolidated factual claims, each with the exact supporting source URLs
- limitations: gaps, contradictions, thin evidence, and empty research tasks
- recommendations: actionable next steps supported by the findings, or an empty list when evidence is insufficient
"""

USER_MESSAGE = """
User question: {user_message}
all findings: {findings}


"""

llm = ChatOpenAI(model="gpt-6-luna", temperature=1, api_key=os.getenv("OPENAI_API_KEY"))

llm = llm.with_structured_output(ResearchReport)


def synthesize(query: str, research_results: list[ResearchResult]) -> ResearchReport:

    findings = [finding.model_dump() for finding in research_results]

    findings_json = json.dumps(findings)

    response = llm.invoke(
        [
            (
                "system",
                SYSTEM_PROMPT,
            ),
            (
                "human",
                USER_MESSAGE.format(user_message=query, findings=findings_json),
            ),
        ]
    )

    return response


def synthesizer_node(state: State):
    print("Synthesizing Agent called")
    question = state["question"]
    research_results = state["research_results"]
    research_report = synthesize(query=question, research_results=research_results)
    return {
        "research_report": research_report,
    }
