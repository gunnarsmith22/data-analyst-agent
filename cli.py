"""Chat with the Data Analyst Agent in the terminal.

Usage:
    python cli.py data/sample_sales.csv
    python cli.py data/sample_sales.csv --question "Which category grew fastest?"
"""
import argparse
import os
import sys
import textwrap
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from agent.agent import DataAnalystAgent, Step
from agent.tools import Dataset

load_dotenv(Path(__file__).resolve().parent / ".env")  # puts ANTHROPIC_API_KEY into the environment

# Windows terminals default to an old encoding that can't print characters like "−" or "→".
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def print_step(step: Step) -> None:
    if step.kind == "thinking":
        print(f"\n  [thinking] {textwrap.shorten(step.content, 220)}")
    elif step.kind == "tool_call":
        print(f"\n  [{step.tool_name}]")
        if step.content:
            print(textwrap.indent(step.content, "    | "))
    elif step.kind == "tool_result":
        label = "error" if step.is_error else "output"
        lines = step.content.splitlines()
        shown = "\n".join(lines[:12]) + (f"\n... ({len(lines) - 12} more lines)" if len(lines) > 12 else "")
        print(f"  [{label}]")
        print(textwrap.indent(shown, "    > "))


def answer(agent: DataAnalystAgent, question: str) -> None:
    try:
        result = agent.ask(question, on_step=print_step)
    except anthropic.AuthenticationError:
        sys.exit("\nThe Claude API rejected the credentials. Check ANTHROPIC_API_KEY in your .env file.")
    except anthropic.APIStatusError as e:
        print(f"\nAPI error ({e.status_code}): {e.message}")
        return
    except anthropic.APIConnectionError:
        print("\nCould not reach the Claude API. Check your internet connection.")
        return
    print("\n" + "=" * 70)
    print(result.text)
    for chart in result.charts:
        print(f"Chart: {chart}")
    print(f"(tokens: {result.input_tokens:,} in / {result.output_tokens:,} out)")
    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about a CSV file.")
    parser.add_argument("csv", help="Path to the CSV file")
    parser.add_argument("--question", "-q", help="Ask one question and exit")
    parser.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    args = parser.parse_args()

    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("No API key found. Copy .env.example to .env and paste your Claude API key into it.")

    agent = DataAnalystAgent(Dataset(args.csv), effort=args.effort)
    if args.question:
        answer(agent, args.question)
        return

    print(f"Loaded {args.csv}. Ask a question (or type 'quit').")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"quit", "exit", "q"}:
            break
        if question:
            answer(agent, question)


if __name__ == "__main__":
    main()
