"""Dynamic parallel agent swarm and its command-line entry point."""

from .agent import app, root_agent


def main() -> None:
    from .cli import main as run

    run()


__all__ = ["app", "root_agent", "main"]
