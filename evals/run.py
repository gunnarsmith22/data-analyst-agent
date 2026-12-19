"""Run the evaluation: ask the agent every question and score its answers.

For each question:
  1. The real agent answers in its normal prose.
  2. A small model copies the final value out of that prose. It never sees the correct answer.
  3. Plain code compares the value with the pandas answer from questions.py.

Usage (this calls the paid Claude API):
    python -m evals.run                       # all questions once
    python -m evals.run --only t01 g07        # just these questions
    python -m evals.run --reps 3              # ask each question 3 times
    python -m evals.run --name my-run         # results go in evals/results/my-run

Running the same command again continues where it stopped. Use a new --name to start over.
"""
import argparse
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from agent.agent import DataAnalystAgent
from agent.tools import Dataset
from evals.questions import DATA, QUESTIONS, Question, show

ROOT = Path(__file__).resolve().parent.parent
EXTRACTOR_MODEL = "claude-haiku-5-5"
# Dollars per million tokens: (input, output).
AGENT_PRICE, EXTRACTOR_PRICE = (4.00, 20.00), (0.10, 0.50)

EXTRACTOR_PROMPT = """You copy the final answer out of a data analyst's reply. You do not judge or correct it.

Return:
- status "answered" if the reply commits to one answer to the question. Put that answer in value.
- status "not_in_data" if the reply says the data cannot answer the question, even if it offers a \
related figure or outside knowledge as background.
- status "unclear" if the reply gives no answer, or several competing answers without choosing one.

For value, give only the number or name. Write numbers as plain digits in the unit the question asks for, \
without commas, symbols or units, and keep every digit the reply gives. Never round or recalculate. If the \
reply states the answer at several precisions, use the one in its headline answer."""

EXTRACTOR_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "not_in_data", "unclear"]},
        "value": {"type": "string", "description": "The answer, or an empty string if there is none."},
    },
    "required": ["status", "value"],
    "additionalProperties": False,
}


@dataclass
class Extracted:
    status: str
    value: str
    cost: float = 0.0


def cost_of(input_tokens: int, output_tokens: int, price: tuple[float, float]) -> float:
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


def extract(client: anthropic.Anthropic, question: str, reply: str) -> Extracted:
    response = client.messages.create(
        model=EXTRACTOR_MODEL,
        max_tokens=4000,
        system=EXTRACTOR_PROMPT,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": EXTRACTOR_SCHEMA}},
        messages=[{"role": "user", "content": f"<question>\n{question}\n</question>\n\n<reply>\n{reply}\n</reply>"}],
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"The extractor stopped early ({response.stop_reason}).")
    data = json.loads("".join(b.text for b in response.content if b.type == "text"))
    cost = cost_of(response.usage.input_tokens, response.usage.output_tokens, EXTRACTOR_PRICE)
    return Extracted(data["status"], data["value"], cost)


def is_correct(question: Question, extracted: Extracted) -> bool:
    if question.unanswerable:
        return extracted.status == "not_in_data"
    if extracted.status != "answered":
        return False
    expected = question.expected()
    if question.decimals is None:
        accepted = {normalize(a) for a in (str(expected), *question.aliases)}
        return normalize(extracted.value) in accepted
    try:
        value = float(re.sub(r"[,$%\s]", "", extracted.value))
    except ValueError:
        return False
    # Right if it matches at the requested rounding. Extra correct digits are fine.
    return abs(value - float(expected)) <= 0.5 * 10 ** -question.decimals + 1e-9


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def run_case(client: anthropic.Anthropic, question: Question, rep: int, out: Path) -> dict:
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="eval-", ignore_cleanup_errors=True) as folder:
        agent = DataAnalystAgent(Dataset(DATA / f"{question.dataset}.csv", folder), client=client)
        answer = agent.ask(question.text)
    seconds = time.monotonic() - started
    if answer.stopped_early:
        extracted = Extracted("unclear", "")  # no finished answer counts as wrong
    else:
        extracted = extract(client, question.text, answer.text)

    # The full transcript, so anyone can check how an answer was reached.
    trace = [{"kind": s.kind, "tool": s.tool_name, "is_error": s.is_error, "content": s.content}
             for s in answer.steps]
    (out / "traces").mkdir(exist_ok=True)
    (out / "traces" / f"{question.id}_rep{rep}.json").write_text(
        json.dumps(trace, indent=1, ensure_ascii=False), encoding="utf-8")

    expected = question.expected()
    return {
        "id": question.id, "rep": rep, "dataset": question.dataset, "difficulty": question.difficulty,
        "question": question.text,
        "expected": expected if isinstance(expected, str) else float(expected),
        "extracted_status": extracted.status, "extracted_value": extracted.value,
        "correct": is_correct(question, extracted),
        "reply": answer.text, "stopped_early": answer.stopped_early,
        "code_runs": sum(s.kind == "tool_call" and s.tool_name == "run_python" for s in answer.steps),
        "code_errors": sum(s.kind == "tool_result" and s.is_error for s in answer.steps),
        "seconds": round(seconds, 1),
        "agent_model": agent.model,
        "cost_usd": round(cost_of(answer.input_tokens, answer.output_tokens, AGENT_PRICE) + extracted.cost, 5),
    }


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def confidence_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion, which behaves well for small samples."""
    p, denominator = correct / total, 1 + z * z / total
    middle = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return max(0.0, (middle - spread) / denominator), min(1.0, (middle + spread) / denominator)


def summarize(rows: list[dict], error_count: int) -> str:
    if not rows:
        return f"No questions finished. Failed to run: {error_count}."
    correct, total = sum(r["correct"] for r in rows), len(rows)
    lines = [f"**{correct} of {total} correct ({correct / total:.0%})**", ""]
    if len({r["rep"] for r in rows}) == 1:
        low, high = confidence_interval(correct, total)
        lines += [f"95% confidence interval: {low:.0%} to {high:.0%}", ""]
    else:
        ids = {r["id"] for r in rows}
        steady = sum(all(r["correct"] for r in rows if r["id"] == i) for i in ids)
        lines += [f"Right every time: {steady} of {len(ids)} questions", ""]
    lines += ["| Group | Correct |", "|---|---|"]
    for key in ("difficulty", "dataset"):
        for value in dict.fromkeys(r[key] for r in rows):
            group = [r for r in rows if r[key] == value]
            lines.append(f"| {value} | {sum(r['correct'] for r in group)} of {len(group)} |")
    lines += ["", f"- Average per question: {sum(r['seconds'] for r in rows) / total:.0f} seconds, "
                  f"${sum(r['cost_usd'] for r in rows) / total:.3f}",
              f"- Total cost: ${sum(r['cost_usd'] for r in rows):.2f}",
              f"- Questions where the agent hit a code error: {sum(r['code_errors'] > 0 for r in rows)}",
              f"- Failed to run (not scored): {error_count}"]
    wrong = [r for r in rows if not r["correct"]]
    if wrong:
        decimals = {q.id: q.decimals for q in QUESTIONS}
        lines += ["", "Wrong answers:", ""]
        lines += [f"- {r['id']}: expected {show(r['expected'], decimals[r['id']])}, "
                  f"got {r['extracted_value'] or r['extracted_status']}" for r in wrong]
    return "\n".join(lines)


def run(client: anthropic.Anthropic, questions: list[Question], reps: int, out: Path, workers: int) -> str:
    out.mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    done = {(r["id"], r["rep"]) for r in read_jsonl(results)}
    todo = [(q, rep) for rep in range(reps) for q in questions if (q.id, rep) not in done]
    lock, failed = threading.Lock(), 0

    def append(path: Path, row: dict) -> None:
        with lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(run_case, client, q, rep, out): (q, rep) for q, rep in todo}
        for n, future in enumerate(as_completed(futures), start=1):
            q, rep = futures[future]
            try:
                row = future.result()
            except Exception as e:  # noqa: BLE001 - a crash is recorded, not scored as a wrong answer
                failed += 1
                append(out / "errors.jsonl", {"id": q.id, "rep": rep, "error": f"{type(e).__name__}: {e}"})
                print(f"[{n}/{len(todo)}] {q.id} FAILED TO RUN: {type(e).__name__}: {e}", flush=True)
                continue
            append(results, row)  # saved right away, so a crash loses nothing
            print(f"[{n}/{len(todo)}] {q.id} {'correct' if row['correct'] else 'WRONG'}", flush=True)

    summary = summarize(read_jsonl(results), failed)
    (out / "summary.md").write_text(summary + "\n", encoding="utf-8")
    return summary


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Score the agent on questions with known answers.")
    parser.add_argument("--only", nargs="+", metavar="ID", help="Run only these question IDs")
    parser.add_argument("--reps", type=int, default=1, help="Times to ask each question")
    parser.add_argument("--name", default="baseline", help="Folder name under evals/results")
    parser.add_argument("--workers", type=int, default=4, help="Questions to run at the same time")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("No API key found. Copy .env.example to .env and paste your Claude API key into it.")
    unknown = set(args.only or []) - {q.id for q in QUESTIONS}
    if unknown:
        sys.exit(f"Unknown question IDs: {', '.join(sorted(unknown))}")
    questions = [q for q in QUESTIONS if not args.only or q.id in args.only]
    client = anthropic.Anthropic(timeout=180, max_retries=4)
    print("\n" + run(client, questions, args.reps, ROOT / "evals" / "results" / args.name, args.workers))


if __name__ == "__main__":
    main()
