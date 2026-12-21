"""Run a request through the swarm using an in-memory ADK session."""

import argparse
import asyncio
import sys

from google.adk.runners import InMemoryRunner
from google.genai import types

from .agent import app, root_agent
from .schemas import FinalReport


async def run_request(request: str) -> FinalReport:
    async with InMemoryRunner(app=app) as runner:
        session = await runner.session_service.create_session(
            app_name=runner.app_name,
            user_id="cli_user",
        )
        final_output = None
        async for event in runner.run_async(
            user_id=session.user_id,
            session_id=session.id,
            new_message=types.Content(
                role="user", parts=[types.Part(text=request)]
            ),
        ):
            if event.error_code:
                raise RuntimeError(event.error_message or event.error_code)
            if event.author == root_agent.name and event.output is not None:
                final_output = event.output

        if final_output is None:
            raise RuntimeError("The workflow finished without a final report.")
        return FinalReport.model_validate(final_output)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the dynamic agent swarm.")
    parser.add_argument("request", nargs="?", help="Request for the agent swarm")
    args = parser.parse_args(argv)
    try:
        request = args.request if args.request is not None else input("Request: ")
        if not request.strip():
            parser.error("Provide a non-empty request.")
        report = asyncio.run(run_request(request))
    except (EOFError, KeyboardInterrupt):
        raise SystemExit(130)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    print(report.model_dump_json(indent=2))
