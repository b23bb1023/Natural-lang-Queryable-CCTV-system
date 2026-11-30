"""Query programs: question -> program (rules or a small language model) -> executor over the memory.

    from cctv_memory.qlang import ProgramEngine
    qe = ProgramEngine(store, clip, translator="rules")           # today: rule parser -> program
    qe = ProgramEngine(store, clip, translator="slm+rules", slm=my_model)   # a model, rules as fallback
    a = qe.ask("who took the red bag after the man in black left?")

`slm` is any callable question -> JSON text / dict (a program, or a function call {"name": "search_memory",
"arguments": {...}}). `prompt_for(question)` and `tool_definition()` give what to feed it; `json_schema()` is for
grammar-constrained decoding.
"""
import json
from typing import Callable, Optional

from .adapter import from_parsed, rules_translate
from .executor import ProgramExecutor
from .schema import Program, json_schema, normalise, parse_program, tool_definition

__all__ = ["Program", "ProgramEngine", "ProgramExecutor", "from_parsed", "rules_translate", "parse_program",
           "json_schema", "tool_definition", "normalise", "prompt_for"]

SYSTEM_PROMPT = """You turn questions about CCTV footage into one call of search_memory.
Rules:
- Never answer the question; only describe what to look for.
- Facts (times, counts, order, who did what, motion, relations) go into the structured fields.
- What things look like goes into 'appearance' (free text) and 'colors'.
- 'me' / 'the camera' means the camera's point of view (heading away_from_camera / toward_camera).
- Conditions that cannot be seen in video tracks (emotions, speech, intentions, names) go into 'unsupported'.
- Times: 24-hour 'HH:MM[:SS]'; set ampm_unknown when the question gives an hour without am/pm.
Return only the JSON arguments."""


def prompt_for(question: str, with_schema: bool = True) -> str:
    s = SYSTEM_PROMPT
    if with_schema:
        s += "\n\nJSON schema:\n" + json.dumps(json_schema(), separators=(",", ":"))
    return s + "\n\nQuestion: " + question.strip() + "\nArguments:"


class ProgramEngine:
    """Drop-in for QueryEngine.ask(): same Answer / Hit objects, answers come from a query program."""

    def __init__(self, store, clip=None, translator: str = "rules", slm: Optional[Callable] = None,
                 include_unexplained: bool = False):
        assert translator in ("rules", "slm", "slm+rules")
        self.executor = ProgramExecutor(store, clip, include_unexplained=include_unexplained)
        self.translator, self.slm = translator, slm
        self.last_source = None
        self.last_error = None
        self.last_repairs = []   # what parse_program had to fix in the model output (empty = clean)

    @property
    def videos(self):
        return self.executor.qe.videos

    def reload(self):
        self.executor.reload()

    def translate(self, question: str) -> Program:
        self.last_error = None
        self.last_repairs = []
        if self.translator != "rules" and self.slm is not None:
            try:
                p = parse_program(self.slm(question), notes=self.last_repairs)
                self.last_source = "slm"
                return p
            except Exception as e:   # invalid / unparsable model output
                self.last_error = str(e)
                if self.translator == "slm":
                    raise
        self.last_source = "rules"
        return rules_translate(question)

    def ask(self, question: str, video: Optional[str] = None):
        p = self.translate(question)
        a = self.executor.answer(question, p, video=video)
        a.source = self.last_source
        return a

    def search(self, text: str, k: int = 8):
        return self.executor.qe.search(text, k)
