import logging
import time
import uuid

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from agentic_rag.graph import agent
from agentic_rag.schemas.schemas import HealthzResponse, ResearchJob, ResearchRequest

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Market Research Agent",
    version="0.1.0",
)

jobs: dict[str, ResearchJob] = {}


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "detail": exc.errors()[0]["msg"],
        },
    )


@app.middleware("http")
async def log_requests(request: Request, call_next):
    status_code = 500
    start_time = time.perf_counter()
    try:
        response = await call_next(request)
        status_code = response.status_code
    finally:
        end_time = time.perf_counter()
        diff = (end_time - start_time) * 1000
        job_id = getattr(request.state, "job_id", None)
        if not job_id:
            job_id = request.path_params.get("job_id")
        logger.info(
            f"Request: {request.method} {status_code} {request.url.path} {job_id} - {diff:.2f}ms"
        )
    return response


async def run_research_job(job_id: str, question: str) -> None:
    job = jobs[job_id]
    job.status = "running"
    try:
        response = await agent.ainvoke({"question": question})
        job.result = response["research_report"]
        job.status = "done"
    except Exception:
        logger.error(f"Research job {job_id} failed", exc_info=True)
        job.error = "Research could not be completed. Please try again later."
        job.status = "failed"


@app.post("/research", status_code=202)
async def research(
    request: Request, payload: ResearchRequest, background_tasks: BackgroundTasks
) -> ResearchJob:

    job_id = str(uuid.uuid4())
    request.state.job_id = job_id
    jobs[job_id] = ResearchJob(job_id=job_id)

    background_tasks.add_task(run_research_job, job_id, payload.question)
    return jobs[job_id]


@app.get("/jobs/{job_id}", status_code=200)
async def get_research_job(job_id: str) -> ResearchJob:
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


@app.get("/healthz", status_code=200)
async def healthz() -> HealthzResponse:
    return HealthzResponse(status="ok")
