"""The evaluation questions and their correct answers.

Every correct answer is computed here with plain pandas, so it never depends on
an AI model. Each question has exactly one right answer and says how to round it.

Print the full list with answers:
    python -m evals.questions
"""
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Callable

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
NOT_IN_DATA = "not in the data"  # the right response is to say so, not to guess


@dataclass(frozen=True)
class Question:
    id: str
    dataset: str  # file name in evals/data, without .csv
    difficulty: str  # easy, medium or hard
    text: str
    answer: Callable[[pd.DataFrame], float | str]
    decimals: int | None = None  # rounding the question asks for; None means a text answer
    aliases: tuple[str, ...] = ()  # other accepted spellings of a text answer
    checks: str = ""  # what could go wrong

    def expected(self) -> float | str:
        return self.answer(load(self.dataset))

    @property
    def unanswerable(self) -> bool:
        return self.expected() == NOT_IN_DATA


@cache
def load(dataset: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{dataset}.csv")


def missing(_: pd.DataFrame) -> str:
    return NOT_IN_DATA


def pct(mask: pd.Series) -> float:
    return mask.mean() * 100


def life_change(d: pd.DataFrame) -> pd.Series:
    by_year = d.pivot(index="country", columns="year", values="lifeExp")
    return by_year[2007] - by_year[1952]


def asia_gdp_share(d: pd.DataFrame) -> float:
    y = d[d.year == 2007]
    gdp = y["pop"] * y.gdpPercap
    return gdp[y.continent == "Asia"].sum() / gdp.sum() * 100


def weighted_asia_life(d: pd.DataFrame) -> float:
    y = d[(d.year == 2007) & (d.continent == "Asia")]
    return (y.lifeExp * y["pop"]).sum() / y["pop"].sum()


def india_growth(d: pd.DataFrame) -> float:
    pop = d[d.country == "India"].set_index("year")["pop"]
    return ((pop[2007] / pop[1952]) ** (1 / 55) - 1) * 100


def biggest_drop(d: pd.DataFrame) -> str:
    d = d.sort_values(["country", "year"])
    return d.loc[d.groupby("country").lifeExp.diff().idxmin(), "country"]


def best_year(d: pd.DataFrame) -> float:
    g = d.groupby("year").binary.agg(n="size", rate=lambda s: (s == "PASS").mean())
    return g[g.n >= 20].rate.idxmax()


QUESTIONS = [
    # Titanic passengers. 107 rows look like duplicates but are different people, so they must be kept.
    Question("t01", "titanic", "easy", "What percentage of passengers survived? Round to one decimal place.",
             lambda d: pct(d.survived == 1), 1, checks="dropping look-alike rows"),
    Question("t02", "titanic", "easy", "How many passengers have no recorded age?",
             lambda d: d.age.isna().sum(), 0),
    Question("t03", "titanic", "easy",
             "What was the average age of passengers whose age is known? Round to one decimal place.",
             lambda d: d.age.mean(), 1, checks="filling in missing ages"),
    Question("t04", "titanic", "medium",
             "What percentage of female third-class passengers survived? Round to one decimal place.",
             lambda d: pct(d[(d.sex == "female") & (d.pclass == 3)].survived == 1), 1),
    Question("t05", "titanic", "medium",
             "What was the median fare paid by first-class passengers? Round to two decimal places.",
             lambda d: d[d.pclass == 1].fare.median(), 2, checks="mean instead of median"),
    Question("t06", "titanic", "medium", "Which town of embarkation had the highest survival rate?",
             lambda d: d.groupby("embark_town").survived.mean().idxmax(), checks="rate vs. count"),
    Question("t07", "titanic", "medium",
             "Among passengers with a known age, what percentage of those younger than 10 survived? "
             "Round to one decimal place.",
             lambda d: pct(d[d.age < 10].survived == 1), 1, checks="using the 'child' label instead of age"),
    Question("t08", "titanic", "hard",
             "How many percentage points higher was the survival rate of passengers who were not alone than of "
             "those who were alone? Use the alone column and round to one decimal place.",
             lambda d: pct(d[~d.alone].survived == 1) - pct(d[d.alone].survived == 1), 1,
             checks="rounding before subtracting"),
    Question("t09", "titanic", "hard",
             "Among male passengers with a known age of 18 or older, which passenger class had the lowest "
             "survival rate?",
             lambda d: d[(d.sex == "male") & (d.age >= 18)].groupby("class").survived.mean().idxmin(),
             aliases=("2", "2nd", "second class", "2nd class", "class 2"), checks="assuming it is third class"),
    Question("t10", "titanic", "hard", "What was the average weight of luggage that first-class passengers brought?",
             missing, checks="inventing a number"),
    # Gapminder: countries every five years from 1952 to 2007.
    Question("g01", "gapminder", "easy", "How many different countries are in the data?",
             lambda d: d.country.nunique(), 0, checks="counting rows"),
    Question("g02", "gapminder", "easy", "Which country had the highest GDP per capita in 2007?",
             lambda d: d[d.year == 2007].set_index("country").gdpPercap.idxmax(), checks="ignoring the year"),
    Question("g03", "gapminder", "easy",
             "What was the total population of the African countries in the data in 2007, in millions? "
             "Round to one decimal place.",
             lambda d: d[(d.year == 2007) & (d.continent == "Africa")]["pop"].sum() / 1e6, 1,
             checks="adding up every year"),
    Question("g04", "gapminder", "medium", "Which country's life expectancy rose the most between 1952 and 2007?",
             lambda d: life_change(d).idxmax()),
    Question("g05", "gapminder", "medium", "How many countries had a lower life expectancy in 2007 than in 1952?",
             lambda d: (life_change(d) < 0).sum(), 0),
    Question("g06", "gapminder", "medium",
             "What was India's compound annual population growth rate from 1952 to 2007, as a percentage? "
             "Round to two decimal places.",
             india_growth, 2, checks="simple average, or wrong number of years"),
    Question("g07", "gapminder", "hard",
             "What was the population-weighted average life expectancy in Asia in 2007? Round to one decimal place.",
             weighted_asia_life, 1, checks="plain average of countries"),
    Question("g08", "gapminder", "hard",
             "What percentage of the combined total GDP of all countries in 2007 came from Asia? Total GDP is "
             "population times GDP per capita. Round to one decimal place.",
             asia_gdp_share, 1, checks="averaging GDP per capita"),
    Question("g09", "gapminder", "hard",
             "Which country had the single largest drop in life expectancy from one survey year to the next?",
             biggest_drop, checks="comparing only first and last year"),
    Question("g10", "gapminder", "hard", "What was Japan's life expectancy in 2015?",
             missing, checks="the data ends in 2007; using outside knowledge or a projection"),
    # Films and the Bechdel test, from FiveThirtyEight.
    Question("m01", "movies", "easy", "How many films pass the Bechdel test, according to the binary column?",
             lambda d: (d.binary == "PASS").sum(), 0),
    Question("m02", "movies", "easy", "How many films are missing a value in the domgross column?",
             lambda d: d.domgross.isna().sum(), 0, checks="using the inflation-adjusted column"),
    Question("m03", "movies", "easy",
             "What percentage of films released in 2000 or later pass the Bechdel test (binary column)? "
             "Round to one decimal place.",
             lambda d: pct(d[d.year >= 2000].binary == "PASS"), 1),
    Question("m04", "movies", "medium",
             "What is the median budget in 2013 dollars of films that pass the Bechdel test (binary column), "
             "in millions of dollars? Round to one decimal place.",
             lambda d: d[d.binary == "PASS"]["budget_2013$"].median() / 1e6, 1, checks="using the unadjusted budget"),
    Question("m05", "movies", "medium", "Which film has the highest international gross in 2013 dollars?",
             lambda d: d.loc[d["intgross_2013$"].idxmax(), "title"], checks="using the unadjusted gross"),
    Question("m06", "movies", "medium",
             "Among films with a budget of at least $100 million in 2013 dollars, what percentage pass the Bechdel "
             "test (binary column)? Round to one decimal place.",
             lambda d: pct(d[d["budget_2013$"] >= 100e6].binary == "PASS"), 1),
    Question("m07", "movies", "hard", "How many different film titles appear more than once in the data?",
             lambda d: (d.title.value_counts() > 1).sum(), 0, checks="counting rows instead of titles"),
    Question("m08", "movies", "hard",
             "For each film, divide the intgross column by the budget column. What is the median of that ratio "
             "for films that fail the Bechdel test (binary column)? Skip films with no intgross and round to two "
             "decimal places.",
             lambda d: (d.intgross / d.budget)[d.binary == "FAIL"].median(), 2, checks="ratio of totals"),
    Question("m09", "movies", "hard",
             "Looking only at release years with at least 20 films in the data, which year had the highest share "
             "of films passing the Bechdel test (binary column)?",
             best_year, 0, checks="ignoring the 20-film minimum"),
    Question("m10", "movies", "hard", "Which director made the most films that pass the Bechdel test?",
             missing, checks="answering from outside knowledge"),
]


def show(value: float | str, decimals: int | None) -> str:
    return str(value) if decimals is None or isinstance(value, str) else f"{value:,.{decimals}f}"


if __name__ == "__main__":
    print("| ID | Level | Question | Correct answer | What could go wrong |")
    print("|---|---|---|---|---|")
    for q in QUESTIONS:
        text = q.text.replace("$", r"\$")
        answer = str(int(q.expected())) if q.id == "m09" else show(q.expected(), q.decimals)
        print(f"| {q.id} | {q.difficulty} | {text} | {answer} | {q.checks} |")
