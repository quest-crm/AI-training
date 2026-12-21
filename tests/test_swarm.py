"""Exercise the real ADK workflow without making model API requests."""

import asyncio
from collections import Counter
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from pydantic import PrivateAttr


REQUEST = "Compare the cost and risk of two approaches to planning a project."
COST_TASK = "Estimate the implementation cost."
RISK_TASK = "Assess the rollout risk."
COST_FINDING = "Approach A costs 100 credits; approach B costs 150 credits."
RISK_FINDING = "Approach A needs a pilot; approach B has a proven rollout."


class StructuredModel(BaseLlm):
    """Model backend with deterministic JSON and a parallelism barrier."""

    _calls: list = PrivateAttr(default_factory=list)
    _specialists_started: int = PrivateAttr(default=0)
    _active_specialists: int = PrivateAttr(default=0)
    _max_active_specialists: int = PrivateAttr(default=0)
    _both_specialists_started: asyncio.Event = PrivateAttr(
        default_factory=asyncio.Event
    )

    async def generate_content_async(self, llm_request, stream=False):
        schema_name = llm_request.config.response_schema.__name__
        user_messages = [
            "".join(part.text or "" for part in content.parts or [])
            for content in llm_request.contents
            if content.role == "user"
        ]
        user_input = user_messages[-1]
        self._calls.append((schema_name, user_input))

        if schema_name == "SwarmPlan":
            result = {
                "objective": "Choose a project approach based on cost and risk.",
                "specialists": [
                    {
                        "specialist_name": "Cost Analyst",
                        "role": "Cost analysis",
                        "task": COST_TASK,
                    },
                    {
                        "specialist_name": "Risk Analyst",
                        "role": "Risk analysis",
                        "task": RISK_TASK,
                    },
                ],
            }
        elif schema_name == "SpecialistReport":
            self._specialists_started += 1
            self._active_specialists += 1
            self._max_active_specialists = max(
                self._max_active_specialists, self._active_specialists
            )
            if self._specialists_started == 2:
                self._both_specialists_started.set()
            try:
                # A sequential workflow cannot pass this barrier: both model
                # requests must start before either specialist can answer.
                await asyncio.wait_for(
                    self._both_specialists_started.wait(), timeout=5
                )
                if COST_TASK in user_input:
                    result = {
                        "specialist_name": "Cost Analyst",
                        "findings": COST_FINDING,
                        "conclusion": "Approach A has the lower initial cost.",
                    }
                elif RISK_TASK in user_input:
                    result = {
                        "specialist_name": "Risk Analyst",
                        "findings": RISK_FINDING,
                        "conclusion": "Approach B has lower rollout risk.",
                    }
                else:
                    raise AssertionError("Specialist did not receive its task")
                yield self._response(result)
            finally:
                self._active_specialists -= 1
            return
        elif schema_name == "FinalReport":
            result = {
                "summary": "Approach A is cheaper; approach B has less risk.",
                "key_findings": [COST_FINDING, RISK_FINDING],
                "recommendation": "Pilot approach A before committing to it.",
            }
        else:
            raise AssertionError(f"Unexpected model schema: {schema_name}")
        yield self._response(result)

    @staticmethod
    def _response(result):
        return LlmResponse(
            content=types.Content(
                role="model", parts=[types.Part(text=json.dumps(result))]
            )
        )


class SwarmWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def test_fresh_message_runs_parallel_specialists_and_synthesizes(self):
        from agent_swarm.agent import app
        from agent_swarm.schemas import FinalReport

        model = StructuredModel(model="offline-test-model")
        # Replace only model construction; ADK still runs the real app,
        # function node, dynamic scheduling, branches and schema validation.
        with patch(
            "google.adk.models.registry.LLMRegistry.new_llm", return_value=model
        ), contextlib.redirect_stdout(io.StringIO()):
            async with InMemoryRunner(app=app) as runner:
                session = await runner.session_service.create_session(
                    app_name=runner.app_name, user_id="test-user"
                )
                self.assertEqual(session.state, {})
                events = [
                    event
                    async for event in runner.run_async(
                        user_id=session.user_id,
                        session_id=session.id,
                        new_message=types.Content(
                            role="user", parts=[types.Part(text=REQUEST)]
                        ),
                    )
                ]

        self.assertFalse([event for event in events if event.error_code])
        self.assertEqual(
            Counter(name for name, _ in model._calls),
            {"SwarmPlan": 1, "SpecialistReport": 2, "FinalReport": 1},
        )
        self.assertEqual(model._calls[0], ("SwarmPlan", REQUEST))
        self.assertEqual(model._calls[-1][0], "FinalReport")
        specialist_inputs = [
            text for name, text in model._calls if name == "SpecialistReport"
        ]
        self.assertTrue(all(REQUEST in text for text in specialist_inputs))
        self.assertEqual(sum(COST_TASK in text for text in specialist_inputs), 1)
        self.assertEqual(sum(RISK_TASK in text for text in specialist_inputs), 1)
        self.assertEqual(model._max_active_specialists, 2)

        branches = {
            author: {event.branch for event in events if event.author == author}
            for author in ("specialist_1", "specialist_2")
        }
        self.assertTrue(all(branches.values()))
        self.assertTrue(all(branch for values in branches.values() for branch in values))
        self.assertTrue(branches["specialist_1"].isdisjoint(branches["specialist_2"]))
        synthesis_input = model._calls[-1][1]
        for expected in (REQUEST, COST_FINDING, RISK_FINDING):
            self.assertIn(expected, synthesis_input)

        outputs = [event.output for event in events if event.output is not None]
        self.assertTrue(outputs)
        report = FinalReport.model_validate(outputs[-1])
        self.assertEqual(report.key_findings, [COST_FINDING, RISK_FINDING])
        self.assertEqual(
            report.recommendation, "Pilot approach A before committing to it."
        )


class ModelConfigurationTests(unittest.TestCase):
    def test_all_agents_share_default_or_explicit_model(self):
        # Separate processes prevent module caching or a local .env from
        # hiding the regression where the factory passed model=None.
        script = """
import json
from agent_swarm.agent import planner_agent, synthesizer_agent
from agent_swarm.agent_factory import create_agent
from agent_swarm.config import MODEL
from agent_swarm.schemas import SpecialistTask

specialist = create_agent(SpecialistTask(
    specialist_name="Analyst", role="Analysis", task="Assess the options"
), 1)
print(json.dumps([MODEL, planner_agent.model, specialist.model, synthesizer_agent.model]))
"""
        root = Path(__file__).resolve().parents[1]
        for configured_model in (None, "gemini-explicit-test-model"):
            with self.subTest(configured_model=configured_model):
                environment = os.environ.copy()
                environment["PYTHON_DOTENV_DISABLED"] = "1"
                environment.pop("GEMINI_MODEL", None)
                if configured_model is not None:
                    environment["GEMINI_MODEL"] = configured_model
                completed = subprocess.run(
                    [sys.executable, "-c", script],
                    cwd=root,
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                models = json.loads(completed.stdout)
                self.assertTrue(models[0])
                self.assertEqual(models, [models[0]] * 4)
                if configured_model is not None:
                    self.assertEqual(models[0], configured_model)


if __name__ == "__main__":
    unittest.main()
