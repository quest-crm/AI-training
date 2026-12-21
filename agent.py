"""Compatibility entry point; the installed implementation is in agent_swarm."""

from agent_swarm.agent import app, root_agent


if __name__ == "__main__":
    from agent_swarm.cli import main

    main()
