# Market Research Agent

Analysts at a professional services firm can spend hours collecting background information before they start a client deliverable. This service turns a focused market research question into a first-pass report with an executive summary, findings linked to sources, limitations and recommendations. It works best when the question names the market, geography, time period and metric the analyst needs.

**Example question** — How did US battery electric vehicle sales and market share change between 2023 and 2024?

**Loom walkthrough** — Recording pending.

## Run with Docker

From the repository root, create a local `.env` using the settings below. Then run the following command with Docker Desktop running.

```bash
docker build --no-cache -t market-research-agent . && docker run --rm --name market-research-agent --env-file .env -p 127.0.0.1:8000:8000 market-research-agent
```

Open [Swagger UI](http://127.0.0.1:8000/docs) or use the examples below in a second terminal. Press Ctrl+C in the server terminal to stop the container. This clears all in-memory jobs.

### Configuration

Supply credentials at runtime. Keep the populated file out of Git and the Docker build context. Use the LangSmith endpoint associated with your workspace. The example uses the AWS US workspace from the development run.

```dotenv
OPENAI_API_KEY=
TAVILY_API_KEY=
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=market-research-agent
LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com
```

The agents and evaluation judge use OpenAI. Check that your account can access the configured model (`gpt-6-luna` in the development setup). Live research and evaluation consume API credits. Use sample questions suitable for sending to external providers and recording in traces.

### Run locally with uv

The project uses Python 3.15 and uv for dependency management. The Docker build uses uv 0.13.7. Run these commands from the project root with the same local environment file. Choose one server at a time on port 8000.

```bash
uv sync
uv run fastapi dev src/agentic_rag/main.py
```

## Submit a question and retrieve the report

```bash
curl -sS http://127.0.0.1:8000/healthz

curl -sS -X POST http://127.0.0.1:8000/research \
  -H 'Content-Type: application/json' \
  -d '{"question":"How did US battery electric vehicle sales and market share change between 2023 and 2024?"}'
```

The service accepts the job immediately with HTTP 202. A typical initial response looks like this.

```json
{
  "job_id": "51cb9fba-d9ad-491f-81b8-f5e0bc669c13",
  "status": "queued",
  "result": null,
  "error": null
}
```

Replace the example ID with the one returned by your request. Repeat the GET while the job is queued or running. Each new POST starts a separate research run.

```bash
curl -sS http://127.0.0.1:8000/jobs/51cb9fba-d9ad-491f-81b8-f5e0bc669c13
```

| Endpoint           | Expected response                                                         |
| ------------------ | ------------------------------------------------------------------------- |
| GET /healthz       | 200 with `{"status":"ok"}`. This checks liveness only.                    |
| POST /research     | 202 with the job, or 400 for an invalid request such as a blank question. |
| GET /jobs/{job_id} | 200 with the current job, or 404 for an unknown ID.                       |

When the status is `done`, inspect `result.question`, `executive_summary`, `key_findings`, `limitations` and `recommendations` inside the report. Each finding pairs a claim with its supporting `source_urls`. If the background job fails, the job status becomes `failed` and the error field contains a user-facing message. Fetching that known job still returns HTTP 200.

## How the research runs

```mermaid
flowchart TD
    A([Start]) --> P[Planner]
    P --> D{Any tasks?}
    D -->|No| I[Insufficient input]
    D -->|Yes| R[Researcher]
    R <-->|Tool calls and evidence| M[Tavily MCP server]
    R --> S[Synthesizer]
    I --> E([End])
    S --> E
```

LangGraph runs the stages in sequence. Inside the researcher node, independent tasks run concurrently with `asyncio.gather`. The Tavily connection represents tool calls inside that node. The synthesizer runs once all the task results are available.

The shared state in `src/agentic_rag/state.py` grows as each node returns an update.

```python
class State(TypedDict):
    question: str
    tasks: list[str]
    research_results: list[ResearchResult]
    research_report: ResearchReport
```

| Stage              | Reads                                               | Writes                                                                                  |
| ------------------ | --------------------------------------------------- | --------------------------------------------------------------------------------------- |
| Planner            | Original question                                   | Up to five independent search tasks using structured output                             |
| Insufficient input | Original question when the planner returns no tasks | A report explaining the scope issue, with empty findings and recommendations            |
| Researcher         | Planned tasks                                       | One result per task, with claims and citation URLs                                      |
| Synthesizer        | Original question and all task results              | A structured report that consolidates overlapping findings and identifies evidence gaps |

A blank question fails request validation. A nonblank question that is too vague or outside market research can complete through the insufficient-input branch without calling Tavily.

### Evidence and MCP

The researcher uses LangChain's `create_agent` with tools discovered by `MultiServerMCPClient` at `https://mcp.tavily.com/mcp` over HTTP. Tavily provides web search and page extraction through one hosted server. The agent can choose among the available tools without a separate Python integration for each operation. Each research task has a budget of five tool calls across all tools.

The researcher checks that every cited URL occurs in the combined tool responses for its task. A missing URL invalidates the entire task result, since removing a citation could leave an unsupported claim. The researcher logs the failure and returns empty findings for that task so other tasks can finish. A URL appearing in a tool response does not establish that the page supports the claim. Review the original sources before using the report in a client deliverable.

### Job handling and tracing

FastAPI schedules work with `BackgroundTasks` so clients can retrieve a job ID while the service waits for model and search calls. This keeps the initial request short. It also means clients must poll. Jobs live in a single process, so use one worker. Restarts lose history and interrupt active work. A durable queue and shared job store would be the first changes for a multi-worker deployment.

Request logs include the method, path, HTTP status, elapsed time and job ID when available. The POST duration measures acceptance. To inspect the full research latency, open the configured LangSmith project, select a completed run and expand the planner, researcher, tool calls and synthesizer. Check individual tool durations and compare the returned evidence with the final findings.

## Evaluation

Start the service on port 8000. In a second terminal, run the evaluation from the repository root with uv and the judge's OpenAI credentials available.

```bash
uv run src/agentic_rag/evals/evals.py
```

The runner reads `golden_tasks.json` beside the script. For each question, it submits a real job and polls once per second with a 180-second timeout. A task passes only if all three checks succeed.

| Check          | Pass condition                                                                                                                   |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| Findings       | The number of key findings meets or exceeds `min_findings`.                                                                      |
| Sources        | The number of distinct URL strings across findings meets or exceeds `min_sources`.                                               |
| Topic coverage | The structured LLM judge finds no missing required topics. It accepts substantive paraphrases and rejects keyword-only mentions. |

**Recorded run — 5 of 5 tasks passed (100.00%).** The runner counts errors and timeouts against the total. The judge sees only claims and required topics. This small sample measures structure and coverage. It cannot establish factual accuracy, source independence or reliability across repeated runs.

## Verify from a fresh clone

Run the following from an existing checkout after pushing your changes. This uses the remote default branch, a temporary directory, a separate image tag and port 8001. Only the environment file comes from the original checkout, and Docker receives it at runtime.

```bash
(
  set -e
  env_file="$PWD/.env"
  remote="$(git remote get-url origin)"
  checkout="$(mktemp -d)"
  git clone "$remote" "$checkout/agentic-rag"
  cd "$checkout/agentic-rag"
  git rev-parse --short HEAD
  test ! -e .env
  docker build --no-cache -t market-research-agent:verify .
  docker run --rm --name market-research-verify --env-file "$env_file" \
    -p 127.0.0.1:8001:8000 market-research-agent:verify
)
```

In a second terminal, open [the clean instance](http://127.0.0.1:8001/docs). Check that health returns 200. Submit one question copied from the golden set, then poll its job ID until completion. Confirm that the report answers the question and contains findings with source URLs. Inspect the corresponding trace. Stop the verification container with Ctrl+C in the first terminal.

## Development workflow

I wrote the code in Cursor and used ChatGPT to plan the implementation, explain unfamiliar concepts and review my code. I tested the planner and researcher separately, inspected the MCP tool messages, and exercised both graph routes before testing the service through FastAPI and Docker.

## Video walkthrough

https://youtu.be/3y1_Utf820w
