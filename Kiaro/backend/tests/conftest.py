"""Pytest isolation defaults so unit/API tests never emit traces to live LangSmith."""
from __future__ import annotations

import os

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGSMITH_API_KEY"] = ""
os.environ["LANGSMITH_AGENT_ID"] = ""
