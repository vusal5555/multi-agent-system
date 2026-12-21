import json
import os
import pathlib
import time

import httpx
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

load_dotenv()

BASE_URL = "http://localhost:8000"


class LLMResponse(BaseModel):
    missing_topics: list[str]
    explanation: str


llm = ChatOpenAI(model="gpt-6-luna", temperature=1, api_key=os.getenv("OPENAI_API_KEY"))

llm = llm.with_structured_output(LLMResponse)


JUDGE_SYSTEM_PROMPT = """
You are an evaluation judge. Your only job is to decide whether the supplied findings substantively address each required topic.

Evaluate exclusively the provided findings. Do not use outside knowledge, and do not infer coverage from the original question or from topics that were not supplied.

A required topic is covered only when the findings contain a substantive treatment of that topic: a claim, explanation, or evidence that actually addresses it. Accept synonyms, paraphrases, and semantically equivalent explanations. Reject superficial keyword mentions, including a topic name that appears without a meaningful claim about it.

Return:
- missing_topics: the required topics that are not substantively covered, using their exact original names. Return an empty list if every required topic is covered.
- explanation: a brief explanation of the verdict.
"""


def load_golden_tasks() -> list[dict]:
    with open(
        pathlib.Path(__file__).parent / "golden_tasks.json", "r", encoding="utf-8"
    ) as f:
        return json.load(f)


def submit_research(question: str) -> str:
    response = httpx.post(
        f"{BASE_URL}/research",
        json={"question": question},
    )
    response.raise_for_status()

    job_id = response.json()["job_id"]
    return job_id


def wait_for_job(job_id: str) -> dict:
    start_time = time.monotonic()
    while True:
        if time.monotonic() - start_time > 180:
            raise TimeoutError(f"Job {job_id} timed out")
        response = httpx.get(f"{BASE_URL}/jobs/{job_id}")
        response.raise_for_status()
        job = response.json()
        if job["status"] == "done":
            return job["result"]

        if job["status"] == "failed":
            raise RuntimeError(job["error"])
        time.sleep(1)


def evaluate_report(report: dict, golden_task: dict) -> dict:

    findings = report["key_findings"]
    num_findings = len(findings)
    num_of_golden_findings = golden_task["min_findings"]

    findings_passed = num_findings >= num_of_golden_findings

    unique_sources = set()

    for finding in findings:
        unique_sources.update(finding["source_urls"])
    sources_passed = len(unique_sources) >= golden_task["min_sources"]

    required_topics = golden_task["required_topics"]
    claims = [finding["claim"] for finding in findings]

    input_dict = {
        "findings": claims,
        "required_topics": required_topics,
    }

    judge_results = llm.invoke(
        [
            (
                "system",
                JUDGE_SYSTEM_PROMPT,
            ),
            (
                "human",
                json.dumps(input_dict),
            ),
        ]
    )

    topics_passed = len(judge_results.missing_topics) == 0

    passed = findings_passed and sources_passed and topics_passed
    explanation = judge_results.explanation

    return {
        "passed": passed,
        "findings_passed": findings_passed,
        "sources_passed": sources_passed,
        "topics_passed": topics_passed,
        "explanation": explanation,
        "missing_topics": judge_results.missing_topics,
    }


def run_evaluation():
    golden_tasks = load_golden_tasks()

    passed_count = 0

    for golden_task in golden_tasks:
        try:
            job_id = submit_research(golden_task["question"])
            report = wait_for_job(job_id)
            evaluation_results = evaluate_report(report, golden_task)
            print(f"task id: {golden_task['id']}")
            print(f"passed: {evaluation_results['passed']}")
            if evaluation_results["passed"]:
                passed_count += 1

            else:
                print(f"explanation: {evaluation_results['explanation']}")
                print(f"missing_topics: {evaluation_results['missing_topics']}")
                print(f"findings_passed: {evaluation_results['findings_passed']}")
                print(f"sources_passed: {evaluation_results['sources_passed']}")
                print(f"topics_passed: {evaluation_results['topics_passed']}")

        except Exception as e:
            print(f"Error: {e}")
            print("--------------------------------")

    return passed_count / len(golden_tasks)


if __name__ == "__main__":
    passed_percentage = run_evaluation()
    print(f"Passed percentage: {passed_percentage:.2%}")
