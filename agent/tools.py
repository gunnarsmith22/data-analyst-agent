"""The two tools the agent can call: describe_dataset and run_python.

Each tool has a JSON schema (sent to Claude so it knows how to call the tool)
and a Python function (run by our code when Claude asks for it).
"""
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

RUNNER = Path(__file__).resolve().parent / "runner.py"
TIMEOUT_SECONDS = 30
MAX_OUTPUT_CHARS = 8000  # keep tool results small so the conversation stays cheap

TOOL_DEFINITIONS = [
    {
        "name": "describe_dataset",
        "description": (
            "Get an overview of the loaded dataset: row and column counts, each column's "
            "type, number of missing values and unique values, and the first rows. "
            "Call this before writing analysis code."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "run_python",
        "description": (
            "Run Python code against the dataset and return what it prints. The data is "
            "already loaded as a pandas DataFrame named `df`; pd, np and plt are imported. "
            "Use print() to see results. To make a chart, draw it with matplotlib (plt) and "
            "do not call plt.show() or savefig: open figures are saved automatically. "
            "Each call starts fresh: variables from earlier calls are gone and df is reloaded. "
            f"Code is stopped after {TIMEOUT_SECONDS} seconds. No internet or file access is needed."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "The Python code to run."},
            },
            "required": ["code"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


@dataclass
class ToolResult:
    """What a tool returns: text for Claude, plus any charts it produced."""

    text: str
    is_error: bool = False
    charts: list[Path] = field(default_factory=list)


class Dataset:
    """A CSV file plus a folder for the charts made while analyzing it."""

    def __init__(self, csv_path: str | Path, output_dir: str | Path = "outputs"):
        self.csv_path = Path(csv_path).resolve()
        self.df = pd.read_csv(self.csv_path)
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._run_count = 0

    def describe(self) -> ToolResult:
        df = self.df
        columns = pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "unique": df.nunique(),
        })
        text = (
            f"File: {self.csv_path.name}\n"
            f"Rows: {len(df):,}  Columns: {df.shape[1]}\n\n"
            f"Columns:\n{columns.to_string()}\n\n"
            f"First 5 rows:\n{df.head().to_string()}"
        )
        return ToolResult(_truncate(text))

    def run_python(self, code: str) -> ToolResult:
        self._run_count += 1
        prefix = f"chart_{self._run_count:03d}"
        try:
            proc = subprocess.run(
                [sys.executable, str(RUNNER), str(self.csv_path), str(self.output_dir), prefix],
                input=code,
                capture_output=True,
                text=True,
                encoding="utf-8",  # Windows otherwise uses an encoding that can't handle "→" etc.
                errors="replace",
                env=_child_env(),
                timeout=TIMEOUT_SECONDS,
                cwd=self.output_dir,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(f"Error: code took longer than {TIMEOUT_SECONDS} seconds and was stopped.",
                              is_error=True)

        charts = sorted(self.output_dir.glob(f"{prefix}_*.png"))
        if proc.returncode != 0:
            output = (proc.stdout + "\n" + proc.stderr).strip()
            return ToolResult(_truncate(output or "Error with no message."), is_error=True)
        output = proc.stdout.strip() or "(The code ran but printed nothing. Use print() to see results.)"
        return ToolResult(_truncate(output), charts=charts)

    def call(self, name: str, tool_input: dict) -> ToolResult:
        """Dispatch a tool call from Claude to the matching method.

        Any unexpected failure is returned as an error result, so the agent can
        react to it instead of the whole program crashing.
        """
        try:
            return self._dispatch(name, tool_input)
        except Exception as e:  # noqa: BLE001 - report every failure back to the agent
            return ToolResult(f"Error: the tool failed unexpectedly ({type(e).__name__}: {e}).", is_error=True)

    def _dispatch(self, name: str, tool_input: dict) -> ToolResult:
        if name == "describe_dataset":
            return self.describe()
        if name == "run_python":
            code = tool_input.get("code")
            if not isinstance(code, str) or not code.strip():
                return ToolResult("Error: run_python needs a non-empty 'code' string.", is_error=True)
            return self.run_python(code)
        return ToolResult(f"Error: unknown tool {name!r}.", is_error=True)


def _child_env() -> dict[str, str]:
    """Environment for the analysis process, without API keys or other secrets.

    The code is written by the model, so it should not be able to print the key.
    """
    secret_words = ("KEY", "TOKEN", "SECRET", "PASSWORD")
    env = {k: v for k, v in os.environ.items() if not any(word in k.upper() for word in secret_words)}
    env["PYTHONUTF8"] = "1"  # the child process needs UTF-8 too
    return env


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n... [output cut off: {len(text) - MAX_OUTPUT_CHARS:,} more characters]"
