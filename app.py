"""Web chat for the Data Analyst Agent.

Usage:
    streamlit run app.py

Streamlit re-runs this whole file on every click, so anything that must survive
(the agent, the conversation) lives in st.session_state.
"""
import os
import tempfile
from pathlib import Path

import anthropic
import streamlit as st
from dotenv import load_dotenv

from agent.agent import Answer, DataAnalystAgent, Step
from agent.tools import Dataset

ROOT = Path(__file__).resolve().parent
SAMPLE_CSV = ROOT / "data" / "sample_sales.csv"
SAMPLE_QUESTIONS = [
    "Which category grew fastest from 2024 to 2025?",
    "Show monthly revenue by region as a chart.",
    "Do bigger discounts lead to larger orders?",
]
# Claude Opus 5.5 prices in dollars per million tokens, for the cost estimate.
INPUT_PRICE, OUTPUT_PRICE = 4.00, 20.00

load_dotenv(ROOT / ".env")  # puts ANTHROPIC_API_KEY into the environment


def escape_dollars(text: str) -> str:
    """Streamlit treats $...$ as a math formula, which garbles answers like "$5 to $10"."""
    return text.replace("$", r"\$")


def start_chat(name: str, data: bytes) -> None:
    """Load a CSV and begin a new conversation about it."""
    # Each chat gets its own folder, so two visitors never see each other's files or charts.
    folder = Path(tempfile.mkdtemp(prefix="data-analyst-"))
    csv_path = folder / Path(name).name
    csv_path.write_bytes(data)
    try:
        dataset = Dataset(csv_path, output_dir=folder / "charts")
    except ValueError as e:  # covers empty files, bad CSV structure and unknown encodings
        st.session_state.load_error = f"Could not read {name} as a CSV file: {e}"
        return
    st.session_state.agent = DataAnalystAgent(dataset)
    st.session_state.turns = []  # list of (question, Answer)
    st.session_state.load_error = None


def on_upload() -> None:
    uploaded = st.session_state.upload
    if uploaded is not None:
        start_chat(uploaded.name, uploaded.getvalue())


def submit(question: str) -> None:
    st.session_state.pending = question
    st.session_state.error = None


def show_step(step: Step) -> None:
    if step.kind in ("thinking", "text"):
        st.caption(escape_dollars(step.content))
    elif step.kind == "tool_call":
        if step.tool_name == "run_python":
            st.markdown("**Running code**")
            st.code(step.content, language="python")
        else:
            st.markdown("**Looking at the dataset**")
    elif step.kind == "tool_result":
        if step.is_error:
            st.markdown(":red[**Error, so the agent will try again**]")
        st.code(step.content, language=None)


def show_answer(answer: Answer) -> None:
    if answer.stopped_early:
        st.warning(answer.stopped_early)
    st.markdown(escape_dollars(answer.text))
    for chart in answer.charts:
        st.image(str(chart))
    cost = (answer.input_tokens * INPUT_PRICE + answer.output_tokens * OUTPUT_PRICE) / 1_000_000
    st.caption(f"{answer.input_tokens:,} tokens in, {answer.output_tokens:,} out, about \\${cost:.3f}")


def steps_label(steps: list[Step]) -> str:
    runs = sum(s.kind == "tool_call" and s.tool_name == "run_python" for s in steps)
    errors = sum(s.kind == "tool_result" and s.is_error for s in steps)
    label = f"Ran code {runs} time{'' if runs == 1 else 's'}" if runs else "How it got this answer"
    return label + (f", recovered from {errors} error{'' if errors == 1 else 's'}" if errors else "")


def answer_question(question: str) -> None:
    """Run the agent, showing each step as it happens."""
    with st.chat_message("assistant"):
        with st.status("Working on it...", expanded=True) as status:
            try:
                answer = st.session_state.agent.ask(question, on_step=show_step)
            except anthropic.AuthenticationError:
                error = "The Claude API rejected the API key. Check ANTHROPIC_API_KEY in your .env file."
            except anthropic.RateLimitError:
                error = "The Claude API is limiting requests right now. Wait a minute and ask again."
            except anthropic.APIStatusError as e:
                error = f"The Claude API returned an error ({e.status_code}): {e.message}"
            except anthropic.APIConnectionError:
                error = "Could not reach the Claude API. Check your internet connection."
            else:
                error = None
                st.session_state.turns.append((question, answer))
            status.update(state="error" if error else "complete")
    st.session_state.error = error


st.set_page_config(page_title="Data Analyst Agent", page_icon=":material/query_stats:")
for key, default in {"agent": None, "turns": [], "pending": None, "error": None, "load_error": None}.items():
    st.session_state.setdefault(key, default)

agent: DataAnalystAgent | None = st.session_state.agent
question = st.session_state.pending
busy = question is not None  # inputs are locked while the agent works, because a click would interrupt it

with st.sidebar:
    st.header("Data")
    st.file_uploader("Upload a CSV", type="csv", key="upload", on_change=on_upload, disabled=busy)
    st.button("Use the sample sales data", on_click=lambda: start_chat(SAMPLE_CSV.name, SAMPLE_CSV.read_bytes()),
              disabled=busy)
    if agent:
        st.button("Clear chat", disabled=busy or not st.session_state.turns,
                  on_click=lambda: start_chat(agent.dataset.csv_path.name, agent.dataset.csv_path.read_bytes()))
    st.caption("Your data is sent to the Claude API to answer questions. Don't upload anything confidential.")

st.title("Data Analyst Agent")

if st.session_state.load_error:
    st.error(st.session_state.load_error)
if not os.getenv("ANTHROPIC_API_KEY"):
    st.error("No API key found. Copy .env.example to .env and paste your Claude API key into it.")
    st.stop()
if agent is None:
    st.write("Ask questions about a CSV in plain English. The agent writes and runs pandas code to answer, "
             "and shows you every step.")
    st.info("Upload a CSV or use the sample sales data in the sidebar to start.")
    st.stop()

df = agent.dataset.df
with st.expander(f"{agent.dataset.csv_path.name}: {len(df):,} rows, {df.shape[1]} columns"):
    st.dataframe(df.head(100))

for past_question, past_answer in st.session_state.turns:
    with st.chat_message("user"):
        st.markdown(escape_dollars(past_question))
    with st.chat_message("assistant"):
        with st.expander(steps_label(past_answer.steps)):
            # The last text step is the answer itself, which is shown below.
            for past_step in past_answer.steps:
                if not (past_step.kind == "text" and past_step.content.strip() in past_answer.text):
                    show_step(past_step)
        show_answer(past_answer)

if st.session_state.error:
    st.error(st.session_state.error)

examples = st.empty()  # a placeholder, so the buttons disappear as soon as a question is asked
if not st.session_state.turns and not busy and agent.dataset.csv_path.name == SAMPLE_CSV.name:
    with examples.container():
        for i, example in enumerate(SAMPLE_QUESTIONS):
            st.button(example, key=f"example_{i}", on_click=submit, args=(example,))

st.chat_input("Ask a question about the data", key="typed", disabled=busy,
              on_submit=lambda: submit(st.session_state.typed))

if busy:
    with st.chat_message("user"):
        st.markdown(escape_dollars(question))
    st.session_state.pending = None
    answer_question(question)
    st.rerun()  # redraw with the finished answer and unlocked inputs
