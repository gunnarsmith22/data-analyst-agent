"""The agent loop.

How it works:
  1. Send the conversation (plus the tool definitions) to Claude.
  2. If Claude replies with tool calls, run each tool and send the results back.
  3. Repeat until Claude gives a final answer (stop_reason "end_turn").

The whole conversation is kept in self.messages, so follow-up questions
("now break that down by region") have the earlier context.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import anthropic

from agent.tools import TOOL_DEFINITIONS, Dataset

MODEL = "claude-opus-5-5"
MAX_TOOL_ROUNDS = 15  # safety limit so a confused agent can't loop forever

SYSTEM_PROMPT = """You are a careful data analyst. The user has loaded a CSV file and asks questions about it.

How to work:
- Start by calling describe_dataset if you have not seen the data yet in this conversation.
- Answer by running pandas code with run_python. Never guess numbers: every figure in your answer must come from code you ran.
- If code fails, read the error, fix the code and try again.
- Check your work when a result looks surprising (for example, missing values, duplicates, or the wrong date range).
- Make a chart when it helps the user see a pattern (trends over time, comparisons between groups). Skip it for single numbers.

How to answer:
- Lead with the direct answer, then the key numbers, then one or two sentences on what they mean.
- Mention any caveat that changes how the result should be read (missing data, small groups, assumptions you made).
- Keep it short. Do not paste code into the answer; the user can see the steps separately."""


@dataclass
class Step:
    """One thing that happened during an answer, for display in a UI or log."""

    kind: str  # "thinking", "text", "tool_call" or "tool_result"
    content: str
    tool_name: str | None = None
    is_error: bool = False
    charts: list[Path] = field(default_factory=list)


@dataclass
class Answer:
    text: str
    steps: list[Step]
    charts: list[Path]
    input_tokens: int = 0
    output_tokens: int = 0
    stopped_early: str | None = None  # why the loop ended without a normal answer, if it did


class DataAnalystAgent:
    def __init__(self, dataset: Dataset, client: anthropic.Anthropic | None = None,
                 model: str = MODEL, effort: str = "high"):
        self.dataset = dataset
        self.client = client or anthropic.Anthropic()  # reads credentials from the environment
        self.model = model
        self.effort = effort
        self.messages: list[dict] = []

    def ask(self, question: str, on_step: Callable[[Step], None] | None = None) -> Answer:
        """Answer one question, running tools as needed. on_step is called live for each step.

        If anything interrupts the answer (an API error, Ctrl+C, a page reload), the
        unfinished turn is removed from the history. Otherwise it could end on a tool
        call with no result, and the API would reject every later question.
        """
        turn_start = len(self.messages)
        try:
            return self._run_loop(question, on_step)
        except BaseException:
            del self.messages[turn_start:]
            raise

    def _run_loop(self, question: str, on_step: Callable[[Step], None] | None) -> Answer:
        steps: list[Step] = []
        charts: list[Path] = []
        input_tokens = output_tokens = 0

        def record(step: Step) -> None:
            steps.append(step)
            if on_step:
                on_step(step)

        self.messages.append({"role": "user", "content": question})

        for _ in range(MAX_TOOL_ROUNDS):
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=TOOL_DEFINITIONS,
                messages=self.messages,
                thinking={"type": "adaptive", "display": "summarized"},
                output_config={"effort": self.effort},
                # If a safety filter declines the request, retry it on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            input_tokens += response.usage.input_tokens
            output_tokens += response.usage.output_tokens

            # Keep Claude's full reply (thinking, text and tool calls) in the history.
            self.messages.append({"role": "assistant", "content": response.content})

            tool_calls = []
            for block in response.content:
                if block.type == "thinking" and block.thinking:
                    record(Step("thinking", block.thinking))
                elif block.type == "text" and block.text.strip():
                    record(Step("text", block.text))
                elif block.type == "tool_use":
                    tool_calls.append(block)

            if response.stop_reason == "tool_use":
                results = []
                for call in tool_calls:
                    shown = call.input.get("code", "") if call.name == "run_python" else ""
                    record(Step("tool_call", shown, tool_name=call.name))
                    result = self.dataset.call(call.name, call.input)
                    record(Step("tool_result", result.text, tool_name=call.name,
                                is_error=result.is_error, charts=result.charts))
                    charts.extend(result.charts)
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": result.text,
                        "is_error": result.is_error,
                    })
                # All results for one turn go back together in a single user message.
                self.messages.append({"role": "user", "content": results})
                continue

            if tool_calls:
                # The reply was cut off mid tool call. Every tool call needs a result,
                # or the next request fails, so answer the calls without running them.
                self.messages.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": c.id, "is_error": True,
                     "content": "Not run: the response was cut off."} for c in tool_calls
                ]})

            text = "\n".join(b.text for b in response.content if b.type == "text").strip()
            stopped = None
            if response.stop_reason == "refusal":
                stopped = "The model declined to answer this request."
            elif response.stop_reason == "max_tokens":
                stopped = "The answer hit the length limit and was cut off."
            elif response.stop_reason != "end_turn":
                stopped = f"Stopped unexpectedly ({response.stop_reason})."
            return Answer(text or (stopped or ""), steps, charts, input_tokens, output_tokens, stopped)

        # Too many rounds. The history ends with tool results, which is still valid:
        # the next question is simply added after them.
        return Answer(
            f"Stopped after {MAX_TOOL_ROUNDS} tool rounds without a final answer.",
            steps, charts, input_tokens, output_tokens, stopped_early="tool round limit",
        )
