from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PlannerSchema(BaseModel):
    tasks: list[str] = Field(
        description="Independent research subtasks required to answer the user's question.",
        max_length=5,
    )


class Finding(BaseModel):
    claim: str = Field(
        description="A factual finding supported by retrieved evidence.",
    )
    source_urls: list[str] = Field(
        description="URLs of the retrieved sources supporting this claim",
        min_length=1,
    )


class ResearchResult(BaseModel):
    task: str = Field(
        description="The research task that was completed",
    )
    findings: list[Finding] = Field(
        description="List of findings from the research",
    )


class ResearchReport(BaseModel):
    question: str = Field(
        description="The user's question that was answered",
    )
    executive_summary: str = Field(
        description="A summary of the research findings for a business executive",
    )
    key_findings: list[Finding] = Field(
        description="Key findings from the research",
    )
    limitations: list[str] = Field(
        description="Acknowledges limitations of the research",
    )
    recommendations: list[str] = Field(
        description="Recommendations for the business",
    )


class ResearchRequest(BaseModel):
    question: str = Field(
        description="The user's question to be answered",
        min_length=1,
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if value.strip() == "":
            raise ValueError("Question cannot be empty")
        return value.strip()


Status = Literal["queued", "running", "done", "failed"]


class ResearchJob(BaseModel):
    job_id: str = Field(
        description="The unique identifier for the research job",
    )
    status: Status = Field(
        description="The status of the research job",
        default="queued",
    )
    result: ResearchReport | None = Field(
        description="The research report for the research job",
        default=None,
    )
    error: str | None = Field(
        description="The error message if the research job failed",
        default=None,
    )


class HealthzResponse(BaseModel):
    status: str = Field(
        description="The status of the service",
        default="ok",
    )
