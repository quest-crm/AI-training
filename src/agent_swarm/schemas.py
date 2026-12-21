"""Structured planner, specialist, and final-report outputs."""

from pydantic import BaseModel, Field
from typing import List


class SpecialistTask(BaseModel):
    specialist_name: str = Field(
        description="Name of the specialist"
    )

    role: str = Field(
        description="Role of this specialist"
    )

    task: str = Field(
        description="Specific task assigned to this specialist"
    )


class SwarmPlan(BaseModel):
    objective: str = Field(
        description="Overall objective of the swarm"
    )

    specialists: List[SpecialistTask] = Field(
        min_length=1,
        max_length=5,
        description="List of specialists required"
    )


class SpecialistReport(BaseModel):
    specialist_name: str
    findings: str
    conclusion: str


class FinalReport(BaseModel):
    summary: str
    key_findings: List[str]
    recommendation: str
