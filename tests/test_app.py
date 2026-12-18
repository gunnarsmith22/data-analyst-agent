"""Offline tests: a scripted fake model stands in for Claude, so these cost nothing to run.

Usage:
    python -m pytest
"""
from pathlib import Path
from types import SimpleNamespace as NS

import anthropic
import pytest
from streamlit.testing.v1 import AppTest

from agent.agent import DataAnalystAgent
from agent.tools import Dataset

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample_sales.csv"


def text(value):
    return NS(stop_reason="end_turn", content=[NS(type="text", text=value)],
              usage=NS(input_tokens=1000, output_tokens=100))


def run_code(code, call_id="t1"):
    return NS(stop_reason="tool_use", usage=NS(input_tokens=1000, output_tokens=100),
              content=[NS(type="tool_use", id=call_id, name="run_python", input={"code": code})])


class FakeClient:
    """Returns the scripted replies in order. An exception in the script is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **_):
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


def connection_error():
    return anthropic.APIConnectionError(request=None)


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-tests")
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def load_sample(app, *replies):
    app.sidebar.button[0].click().run()
    app.session_state["agent"].client = FakeClient(*replies)
    return app


def shown(app):
    return "\n".join(m.value for m in app.markdown)


def test_question_with_error_recovery_and_chart(app):
    load_sample(app,
                run_code("print(df['nope'])"),
                run_code("plt.plot([1, 2]); print('ok')", "t2"),
                text("Revenue rose from $5 to $10."))
    app.chat_input[0].set_value("How did revenue change?").run()
    assert not app.exception
    assert r"Revenue rose from \$5 to \$10." in shown(app)
    assert "Ran code 2 times, recovered from 1 error" in [e.label for e in app.expander]
    _, answer = app.session_state["turns"][0]
    assert len(answer.charts) == 1 and answer.charts[0].exists()
    assert not app.chat_input[0].disabled


def test_api_error_is_shown_and_chat_continues(app):
    load_sample(app, run_code("print(1)"), connection_error(), text("Second try worked."))
    app.chat_input[0].set_value("First").run()
    assert not app.exception
    assert "Could not reach" in app.error[0].value
    assert app.session_state["agent"].messages == []
    app.chat_input[0].set_value("Second").run()
    assert "Second try worked." in shown(app)
    assert not app.error


def test_interrupted_turn_leaves_history_valid(tmp_path):
    agent = DataAnalystAgent(Dataset(SAMPLE, tmp_path), client=FakeClient(text("Hi"), run_code("print(1)")))
    agent.ask("one")

    def interrupt(_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        agent.ask("two", on_step=interrupt)
    assert [m["role"] for m in agent.messages] == ["user", "assistant"]


def test_analysis_code_cannot_see_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-tests")
    result = Dataset(SAMPLE, tmp_path).run_python("import os; print(os.getenv('ANTHROPIC_API_KEY'))")
    assert result.text == "None"


@pytest.mark.parametrize("data", [b"", b"name\n\xff\xfe\xfa\n", b"a,b\n1,2\n1,2,3,4\n"])
def test_bad_upload_shows_error(app, data):
    app.file_uploader[0].upload("bad.csv", data, "text/csv").run()
    assert not app.exception
    assert "Could not read bad.csv" in app.error[0].value


def test_upload_starts_chat(app):
    app.file_uploader[0].upload("my.csv", b"a,b\n1,2\n", "text/csv").run()
    assert not app.exception
    assert app.session_state["agent"].dataset.df.shape == (1, 2)
