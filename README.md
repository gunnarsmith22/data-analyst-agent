# Data Analyst Agent

Ask questions about any CSV in plain English. An AI agent writes pandas code, runs it, fixes its own errors, draws charts, and explains what it found.

**Evaluation: 30 of 30 correct** on questions about three public datasets ([details](#evaluation)).

![The agent answering a follow-up question about which region grew most](docs/follow-up.png)

A chart the agent made when asked to "show monthly revenue by region as a chart":

![Line chart of monthly revenue for four regions](docs/chart.png)

## What it does

- **Answers come from code.** The agent is told never to guess a number, and every step it takes is shown: the code, the output and any errors.
- **Recovers from errors.** When its code fails, it reads the error message and tries again.
- **Remembers the conversation.** Follow-ups like "and for that category, which region grew most?" work.
- **Shows the cost.** Each answer lists its tokens and estimated price. The sample questions cost about 3 cents each.

## How it works

The agent loop is written by hand, without an agent framework, in [`agent/agent.py`](agent/agent.py):

1. Send the question and the tool definitions to Claude.
2. If Claude asks to use a tool, run it and send back the result.
3. Repeat until Claude gives a final answer, up to 15 rounds.

The agent has two tools ([`agent/tools.py`](agent/tools.py)):

| Tool | What it does |
|---|---|
| `describe_dataset` | Returns column types, missing values, unique counts and the first rows |
| `run_python` | Runs pandas and matplotlib code on the data, then returns the printed output, any error and the charts |

Built with Python, the [Claude API](https://platform.claude.com/docs), pandas, matplotlib and Streamlit.

## Run it yourself

You need Python 3.11 or later and a [Claude API key](https://platform.claude.com). API usage is billed to your account.

```
git clone https://github.com/gunnarsmith22/data-analyst-agent.git
cd data-analyst-agent
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on Mac and Linux. Then install the packages:

```
pip install -r requirements.txt
```

Copy `.env.example` to `.env`, paste in your API key, and start the web app:

```
streamlit run app.py
```

Or use it in the terminal:

```
python cli.py data/sample_sales.csv
```

The sample sales data is fictional. [`data/make_sample_data.py`](data/make_sample_data.py) generates it.

## Tests

The tests replace Claude with a scripted fake model, so they need no API key and cost nothing:

```
pip install -r requirements-dev.txt
python -m pytest
```

## Evaluation

I tested the agent on [30 questions](evals/QUESTIONS.md) about three public datasets: Titanic passengers, Gapminder country data, and FiveThirtyEight's Bechdel test film data.

| Level | Correct |
|---|---|
| Easy | 9 of 9 |
| Medium | 10 of 10 |
| Hard | 11 of 11 |

Each question took about 7 seconds and cost $0.025 on average. The run was on 2026-12-18 with `claude-opus-5-5`.

**How it's graded**

1. The correct answers are computed with plain pandas in [`evals/questions.py`](evals/questions.py), not by an AI.
2. The agent answers in its normal prose.
3. A small model copies the final value out of that prose, without seeing the correct answer.
4. Plain code compares the two. An answer rounded the wrong way counts as wrong.

Three questions can't be answered from the data, and the agent is only right if it says so. Every reply and step is saved in [`evals/results/baseline`](evals/results/baseline).

**What the score doesn't show**

- With 30 questions asked once each, the 95% confidence interval is 89% to 100%. A perfect score doesn't mean the agent is always right.
- The questions are precisely worded. Vague questions are harder and aren't tested.
- Only the main answer is graded, not side comments or charts.
- The agent's code never failed during this run, so it doesn't test error recovery. The offline tests cover that.

Run it yourself (about $1 of API usage):

```
python -m evals.run --name my-run
```

## Limitations

- **Not a secure sandbox.** The agent's code runs in a separate process with a 30-second limit and without API keys in its environment, but it can still read files on the computer. Run it locally with data you trust.
- **It can make mistakes.** In earlier testing outside the evaluation, the totals matched a separate pandas check, but the agent once rounded 33.65% to 33.7% instead of 33.6%, and once described monthly averages as a range. Check important numbers against the code it shows.
- **Data leaves your computer.** The agent sends column details, sample rows and code output to the Claude API, so don't use confidential data.

## Next steps

- A harder evaluation with vague questions, messier data and checks on side comments
- A hosted demo with proper isolation for the agent's code
