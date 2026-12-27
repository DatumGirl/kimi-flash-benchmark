from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Task:
    id: str
    family: str
    prompt: str
    grade: Callable[[Any], tuple]          # answer -> (score from 0 to 1, detail)
    oracle: str = ""                       # known-correct answer, used by tests and --mock
    system: str = ""
    tools: list = field(default_factory=list)
    script: list = field(default_factory=list)  # known-correct tool calls
    make_env: Callable = None
