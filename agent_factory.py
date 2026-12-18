import os
from dotenv import load_dotenv
from google.adk.agents import Agent
from .schemas import SpecialistTask, SpecialistReport

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL")


def create_agent(
    specialist: SpecialistTask,
    index: int
) -> Agent:

    agent = Agent(
        name=f"specialist_{index}",
        model=MODEL,
        description=specialist.role,
        instruction=f"""
        You are a specialized AI agent.

        Your name: {specialist.specialist_name}

        Your role: {specialist.role}

        Your assigned task:
        {specialist.task}

        Instructions:
        1. Focus only on your assigned task.
        2. Analyze the user's request carefully.
        3. Provide useful and factual findings.
        4. Do not perform tasks assigned to other specialists.
        5. Return your findings and conclusion.
        """,

        output_schema=SpecialistReport
    )

    return agent