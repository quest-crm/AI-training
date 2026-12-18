import os
import json
import asyncio

from dotenv import load_dotenv
from google.adk.apps import App
from google.adk import Agent, Context, Workflow
from google.adk.workflow import node

from .schemas import (
    SwarmPlan,
    SpecialistReport,
    FinalReport
)

from .agent_factory import create_agent


load_dotenv()

MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)


# Planner Agent

planner_agent = Agent(
    name="planner_agent",

    model=MODEL,

    instruction="""
    You are an expert AI workflow planner.

    Analyze the user's request.

    Decide:
    1. What work needs to be done?
    2. How many specialist agents are required?
    3. What role should each specialist perform?
    4. What specific task should each specialist handle?

    Rules:
    - Create only necessary specialists.
    - Create between 1 and 5 specialists.
    - Give each specialist an independent task.
    - Avoid overlapping responsibilities.
    - Do not perform the actual research yourself.
    """,

    output_schema=SwarmPlan
)


# Final Synthesizer Agent

synthesizer_agent = Agent(
    name="synthesizer_agent",

    model=MODEL,

    instruction="""
    You are the final report synthesizer.

    You will receive reports from multiple specialist agents.

    Your responsibilities:
    1. Combine their findings.
    2. Identify important insights.
    3. Resolve conflicting findings where possible.
    4. Generate a consolidated recommendation.

    Do not invent information that is not present
    in the specialist reports.
    """,

    output_schema=FinalReport
)

# Dynamic Swarm Workflow

@node(name="dynamic_agent_swarm", rerun_on_resume=True)
async def dynamic_agent_swarm(
    ctx: Context,
    user_request: str
):

    # STEP 1: Ask planner to create a plan

    plan_result = await ctx.run_node(
        planner_agent,
        user_request
    )

    # Validate planner output using Pydantic

    if isinstance(plan_result, SwarmPlan):
        plan = plan_result

    elif isinstance(plan_result, str):
        plan = SwarmPlan.model_validate_json(plan_result)

    else:
        plan = SwarmPlan.model_validate(plan_result)


    print("\nPLANNER DECISION")
    print("Objective:", plan.objective)
    print("Specialists:", len(plan.specialists))


    # STEP 2: Dynamically create specialists

    specialist_agents = []

    for index, specialist in enumerate(
        plan.specialists,
        start=1
    ):

        agent = create_agent(
            specialist,
            index
        )

        specialist_agents.append(
            (agent, specialist)
        )


    # STEP 3: Execute specialists concurrently

    tasks = []

    for agent, specialist in specialist_agents:

        specialist_input = f"""
        User Request:
        {user_request}

        Overall Objective:
        {plan.objective}

        Your Assigned Task:
        {specialist.task}
        """

        tasks.append(
            ctx.run_node(
                agent,
                specialist_input,
                use_sub_branch=True
            )
        )


    # Wait for all specialists

    specialist_results = await asyncio.gather(
        *tasks
    )


    # STEP 4: Collect specialist reports

    reports = []

    for result in specialist_results:

        if isinstance(result, SpecialistReport):
            report = result

        elif isinstance(result, str):
            report = SpecialistReport.model_validate_json(
                result
            )

        else:
            report = SpecialistReport.model_validate(
                result
            )

        reports.append(
            report.model_dump()
        )


    print("\nSPECIALIST REPORTS")
    print(json.dumps(reports, indent=2))


    # STEP 5: Synthesize final response

    synthesis_input = f"""
    Original User Request:
    {user_request}

    Planner Objective:
    {plan.objective}

    Specialist Reports:
    {json.dumps(reports, indent=2)}
    """

    final_result = await ctx.run_node(
        synthesizer_agent,
        synthesis_input
    )

    return final_result


# Root Workflow

root_agent = Workflow(
    name="agent_swarm",
    edges=[
        ("START", dynamic_agent_swarm)
    ]
)

app = App(name="dynamic_parallel_agent", root_agent=root_agent)