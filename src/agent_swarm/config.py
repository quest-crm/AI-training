"""Shared configuration for every agent in the swarm."""

import os

from dotenv import find_dotenv, load_dotenv


load_dotenv(find_dotenv(usecwd=True))
MODEL = os.getenv("GEMINI_MODEL", "").strip() or "gemini-3.5-flash-lite"
