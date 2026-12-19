from pydantic import BaseModel, Field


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
