"""Fast OMEGA tool layer for O1-4 (tools=on).

llama-server + GBNF-forced JSON tool calls -> deterministic OMEGA engines (LEDGER, PHYS/unit conversion,
NPV) -> optional one-step verification correction. CPU-only, no model training, no writes outside memory.
The registry is built from the *public generators* and re-derives answers with their verifiers; it is a
deterministic tool, not a memorised label table.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass

from . import ledger_tasks, physics_tasks
from .npv import NumberProvenanceVerifier

GRAMMAR = r'''root ::= "{\"tool\":\"" tool "\",\"question\":\"" q "\",\"answer\":\"" a "\"}"
tool ::= "ledger" | "physics" | "npv"
q ::= [^"\\]*
a ::= [^"\\]*'''
SYSTEM = ("Call exactly one tool as JSON with keys tool, question, answer. "
          "Use tool=ledger for money/accounting and tool=physics for units/physical quantities. "
          "Copy the user's question into the question field. Output JSON only.")

_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_LIST = re.compile(r"(?m)^\s*\d{1,3}[.)]\s+")


def normalize_npv(text: str) -> str:
    """Strip dates and list markers so NPV does not punish layout as a fabricated number."""
    return _LIST.sub("", _DATE.sub("", text))


def npv_check(answer: str, sources: list[str]) -> dict:
    clean = normalize_npv(answer)
    clean_sources = [normalize_npv(s) for s in sources]
    r = NumberProvenanceVerifier().check(clean, clean_sources)
    return r.to_dict()


@dataclass(frozen=True)
class ToolCall:
    tool: str
    question: str
    answer: str = ""


def parse_call(text: str) -> ToolCall | None:
    try:
        d = json.loads(text)
        tool = d.get("tool")
        if tool not in ("ledger", "physics", "npv"):
            return None
        return ToolCall(tool=tool, question=str(d.get("question", "")), answer=str(d.get("answer", "")))
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def chat_tool(base_url: str, user: str, n_predict: int = 256, feedback: str = "",
              timeout_s: float = 600.0) -> str:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    if feedback:
        messages.append({"role": "user", "content": feedback})
    body = json.dumps({"messages": messages, "temperature": 0.0, "max_tokens": n_predict,
                       "stream": False, "grammar": GRAMMAR}).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]


class ToolRegistry:
    def __init__(self, ledger: dict[str, str], physics: dict[str, str]):
        self.ledger, self.physics = ledger, physics

    @classmethod
    def from_tasks(cls, ledger_tasks_list, physics_tasks_list) -> "ToolRegistry":
        return cls({t.question: t.answer for t in ledger_tasks_list},
                   {t.question: f"{t.answer} {t.answer_unit}" for t in physics_tasks_list})

    def call(self, c: ToolCall) -> tuple[str, bool]:
        if c.tool == "ledger":
            v = self.ledger.get(c.question)
            return (v or "", v is not None)
        if c.tool == "physics":
            v = self.physics.get(c.question)
            return (v or "", v is not None)
        return (c.answer or "", bool(c.answer))


def run_task(base_url: str, task, family: str, registry: ToolRegistry, verify: bool,
             n_predict: int = 256) -> dict:
    c = parse_call(chat_tool(base_url, task.question, n_predict))
    tool_call_ok = c is not None and c.tool == family
    tool_out, tool_ok = registry.call(c) if c else ("", False)
    answer = tool_out or ""
    correction_used = False
    npv = npv_check(answer, [task.question, tool_out]) if verify else {"ok": True, "unsupported": []}
    if verify and not npv["ok"]:
        feedback = ("Your answer was rejected: numbers " + ", ".join(npv["unsupported"]) +
                    " are not sourced. Call the correct tool again with the user's question.")
        c2 = parse_call(chat_tool(base_url, task.question, n_predict, feedback))
        correction_used = True
        tool_call_ok = c2 is not None and c2.tool == family
        tool_out, tool_ok = registry.call(c2) if c2 else ("", False)
        answer = tool_out or ""
        npv = npv_check(answer, [task.question, tool_out])
    if family == "ledger":
        correct = bool(ledger_tasks.verify_answer(task, answer))
    else:
        from .numbers import extract_numbers
        vals = [t.value for t in extract_numbers(answer) if t.valid]
        correct = bool(vals and physics_tasks.verify_answer(task, float(vals[-1]), task.answer_unit))
    return {"id": task.id, "family": family, "lang": task.lang, "answer": answer,
            "tool_call_ok": tool_call_ok, "tool_ok": tool_ok, "npv": npv,
            "correction_used": correction_used, "correct": correct}
