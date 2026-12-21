# AI-training
Hands on learning repository covering Python, ADK, AI agents and practical AI implementations.

The agent swarm plans a request, runs between one and five specialist agents
concurrently, and combines their reports into a final recommendation.

Requires Python 3.14 or newer and a Gemini API key. Install the locked dependencies:

```sh
uv sync --frozen
cp .env.example .env
```

Set `GOOGLE_API_KEY` in `.env` to your key. `GEMINI_MODEL` is optional and defaults
to `gemini-3.5-flash-lite` for every agent. Environment variables take precedence
over `.env`. The key file is ignored by Git.

Run a request from the repository root:

```sh
uv run agent-swarm "Compare two approaches to planning a project."
```

`uv run python agent.py "Your request"` and
`uv run python -m agent_swarm "Your request"` use the same runner. With no request
argument, the command prompts for one. Each run uses an in-memory session.

For the ADK CLI, target the installed source package, whose name is a valid Python
identifier:

```sh
uv run adk run --in_memory src/agent_swarm "Your request"
```

The swarm implementation lives in `src/agent_swarm/` and is included in the
installed package. The root Python files preserve the original import paths.

Run the regression tests without making model API calls:

```sh
uv run python -m unittest discover -s tests -v
```
