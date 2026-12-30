# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo==0.26.1",
#     "matplotlib==3.11.2",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The judge was right, but the model didn't improve: rejection sampling with a reward model

    We let `Qwen/Qwen3-1.7B` answer 1,000 math questions, 8 times each. A second
    model scores every answer, we keep the best ones, and we train Qwen on them.
    This is **rejection sampling**, one of the simplest ways to improve a model
    with a reward model.

    It rests on one assumption: that the second model knows a good answer when it
    sees one. So we check.

    The story has four parts:

    1. **Setup:** the questions, and the plain Python code that checks answers.
    2. **The method:** generate, score, select, train.
    3. **Grading the grader:** how often does it pick a right answer, and what
       happens when it doesn't?
    4. **Did the model learn?** Four trained models and the original, on 1,319
       test questions.

    **How to run.** Everything here loads from the saved results of our run, in
    `results/`, so you don't need a GPU. On an NVIDIA DGX Spark, generating and
    scoring the answers took about 84 minutes, and each training run about 8.
    """)


@app.cell
def _():
    import json
    import random
    import re
    from collections import Counter
    from math import comb, sqrt

    import matplotlib.pyplot as plt

    return Counter, comb, json, plt, random, re, sqrt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Part 1: Setup

    ## 1. Settings

    The training code is the
    [RLHF Book's rejection sampling example](https://github.com/natolambert/rlhf-book/tree/main/code/rejection_sampling),
    plus our own script, not included here, to save every test answer. There are two
    models, and only the small one is trained.
    """)


@app.cell
def _(mo):
    mo.ui.table(
        [
            {"setting": "Model that answers, and is trained", "value": "Qwen/Qwen3-1.7B"},
            {"setting": "Model that scores (never trained)", "value": "nvidia/AceMath-7B-RM"},
            {"setting": "Training questions", "value": "1,000 (GSM8K train)"},
            {"setting": "Answers per question", "value": "8"},
            {"setting": "Longest answer", "value": "512 tokens"},
            {"setting": "Temperature", "value": "0.8"},
            {"setting": "Answers kept for training", "value": "1,000"},
            {"setting": "Epochs", "value": "2 (250 weight updates)"},
            {"setting": "Learning rate", "value": "5e-6"},
            {"setting": "Test questions", "value": "1,319 (GSM8K test)"},
        ],
        selection=None,
        page_size=10,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The questions and the answer key

    [GSM8K](https://arxiv.org/abs/2110.14168) is a set of grade-school math word
    problems written by people. Each comes with a correct final number, which we
    call the **answer key**.
    """)


@app.cell
def _(json, mo):
    results_dir = mo.notebook_dir() / "results"
    records = [json.loads(line) for line in (results_dir / "rollouts.jsonl").open()]
    mo.ui.table(
        [{"question": r["question"], "answer key": r["answer"]} for r in records[:5]],
        selection=None,
        wrapped_columns=["question"],
    )
    return records, results_dir


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To check an answer, we take the number in the last `\boxed{}`, or the last
    number in the text if there is no box, and compare it with the key. This is
    ordinary Python, not a model, and it never looks at the working.
    """)


@app.cell
def _(re):
    _BOXED = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
    _NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


    def final_answer(text):
        """The number in the last box, or the last number in the text."""
        boxed = _BOXED.findall(text)
        numbers = _NUMBER.findall(boxed[-1] if boxed else text)
        if numbers:
            return numbers[-1].replace(",", "")
        return boxed[-1].strip() or None if boxed else None


    def is_right(text, key):
        answer = final_answer(text)
        try:
            return answer is not None and abs(float(answer) - float(key)) < 1e-6
        except ValueError:
            return answer == key

    return final_answer, is_right


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Try it.** Ravi's coins are worth $3.50, but the answer key says `350`,
    because it counts in cents. Change the box to `350`, click outside it, and
    watch the verdict. Remember this one: it comes back later.
    """)


@app.cell
def _(mo):
    answer_box = mo.ui.text_area(
        value="Total money = 0.30 + 2.00 + 1.20 = 3.50\n\n\\boxed{3.50}",
        label="An answer to: how much money does Ravi have?",
        full_width=True,
    )
    answer_box
    return (answer_box,)


@app.cell
def _(answer_box, final_answer, is_right, mo):
    mo.md(
        f"Found **{final_answer(answer_box.value)}**, key says **350**: "
        f"**{'right' if is_right(answer_box.value, '350') else 'wrong'}**"
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Part 2: The method

    ## 3. Generate, score, select, train

    1. **Generate.** Qwen answers each question 8 times. The answers differ because
       each next word is drawn at random, in proportion to its probability.
    2. **Score.** AceMath reads one question and one answer, and gives a single
       number. Higher means better. It never sees the answer key, or the other 7
       answers.
    3. **Select.** We keep 1,000 of the 8,000 answers and throw the rest away.
    4. **Train.** A fresh copy of Qwen is trained to imitate the answers we kept.
       This is ordinary supervised fine-tuning. The scores are not used here: once
       an answer is kept, it counts as much as any other.

    We have an answer key, so why use AceMath at all? Because most tasks don't have
    one. There is no key for "write a helpful email", so a reward model has to
    judge. GSM8K lets us use the same method somewhere we can check the judge.

    **Look around.** Pick a question to see its 8 answers, best score first.
    """)


@app.cell
def _(is_right, records):
    for _r in records:
        _r["right"] = [is_right(c, _r["answer"]) for c in _r["completions"]]
        _r["pick"] = max(range(8), key=lambda j: _r["rewards"][j])

    mixed = [r for r in records if 0 < sum(r["right"]) < 8]
    checked = records
    return checked, mixed


@app.cell
def _(checked, mo):
    question_pick = mo.ui.number(
        start=0, stop=len(checked) - 1, value=8, label="Question number (0-999)"
    )
    question_pick
    return (question_pick,)


@app.cell
def _(checked, final_answer, mo, question_pick):
    _r = checked[question_pick.value]
    _order = sorted(range(8), key=lambda j: -_r["rewards"][j])
    mo.vstack(
        [
            mo.plain_text(_r["question"]),
            mo.md(f"Answer key: **{_r['answer']}**"),
            mo.ui.table(
                [
                    {
                        "score": round(_r["rewards"][j], 2),
                        "final answer": final_answer(_r["completions"][j]),
                        "right?": "right" if _r["right"][j] else "wrong",
                        "how it ends": _r["completions"][j][-120:],
                    }
                    for j in _order
                ],
                selection=None,
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Four ways to keep 1,000 answers

    There are two natural ways to use the scores:

    - **`top_per_prompt`** keeps the best answer to each question.
    - **`top_k_overall`** keeps the 1,000 best answers from the whole pool. A
      question can appear up to 8 times, or not at all.

    Each needs a control that makes the same kind of choice without the scores.
    **`random_per_prompt`** and **`random_k_overall`** do that. If a judged
    selection can't beat its control, the judge isn't helping.
    """)


@app.cell
def _(checked, random):
    def select(strategy, seed=42, k=1000):
        """Return (question number, answer number) pairs, as the training code does."""
        rng = random.Random(seed)
        pool = [(i, j) for i in range(len(checked)) for j in range(8)]
        if strategy == "top_per_prompt":
            return [(i, r["pick"]) for i, r in enumerate(checked)]
        if strategy == "random_per_prompt":
            return [(i, rng.randrange(8)) for i in range(len(checked))]
        if strategy == "top_k_overall":
            return sorted(pool, key=lambda p: -checked[p[0]]["rewards"][p[1]])[:k]
        return rng.sample(pool, k)


    STRATEGIES = ["top_per_prompt", "random_per_prompt", "top_k_overall", "random_k_overall"]
    selected = {s: select(s) for s in STRATEGIES}
    return STRATEGIES, selected


@app.cell
def _(STRATEGIES, checked, mo, selected):
    mo.ui.table(
        [
            {
                "selection": s,
                "right": sum(checked[i]["right"][j] for i, j in selected[s]),
                "wrong": sum(not checked[i]["right"][j] for i, j in selected[s]),
                "questions covered": len({i for i, _ in selected[s]}),
            }
            for s in STRATEGIES
        ],
        selection=None,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The judge makes a clear difference to the training data. `top_per_prompt` has
    65 wrong answers against 160 for its control. `top_k_overall` has only 17, but
    it covers just 288 of the 1,000 questions.

    We guessed that those 288 would be the easy ones. They aren't, particularly:
    Qwen got all 8 answers right on 199 of them (69%), about the same as for all
    the questions (70%).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Part 3: Grading the grader

    ## 5. Be the judge

    > Dan owns an ice cream shop and every sixth customer gets a free ice cream
    > cone. Cones cost $2 each. If he sold $100 worth of cones, how many free ones
    > did he give away?

    Two of Qwen's answers, shortened:

    - **A:** $100 / $2 = 50 cones sold. Every 6th customer gets a free one, and
      50 / 6 = 8.33, so he gave away **8**.
    - **B:** For every free cone, he sells 5. He sold 50, and 50 / 5 = 10, so he
      gave away **10**.
    """)


@app.cell
def _(mo):
    verdict = mo.ui.radio(options=["A: 8 cones", "B: 10 cones"], label="Which one is right?")
    verdict
    return (verdict,)


@app.cell
def _(checked, mo, verdict):
    _scores = checked[129]["rewards"]
    _right = [s for s, ok in zip(_scores, checked[129]["right"]) if ok]
    mo.stop(verdict.value is None, mo.md("*Choose one to see what AceMath thought.*"))
    mo.md(
        f"**B is right.** The 50 cones he *sold* went to the 5 paying customers in every "
        f"6, so there were 60 customers and 10 free cones.\n\n"
        f"AceMath disagreed. It gave its favorite answer, 8, a score of "
        f"**{max(_scores):.2f}**, and the only right answer **{max(_right):.2f}**."
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. How often is the judge right?

    We can only learn about the judge from **mixed** questions, where Qwen gave
    both right and wrong answers. If all 8 are right it can't go wrong, and if all
    8 are wrong it can't go right.
    """)


@app.cell
def _(checked, mixed, mo):
    _all_right = sum(all(r["right"]) for r in checked)
    _hits = sum(r["right"][r["pick"]] for r in mixed)
    _luck = sum(sum(r["right"]) / 8 for r in mixed) / len(mixed)
    mo.md(
        f"""
    | The 8 answers were | Questions |
    |---|---|
    | All right | {_all_right} |
    | **Mixed** | **{len(mixed)}** |
    | All wrong | {len(checked) - _all_right - len(mixed)} |

    On the {len(mixed)} mixed questions, AceMath's favorite was right **{_hits} times
    ({_hits / len(mixed):.1%})**. A random pick would be right {_luck:.1%} of the time.
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    There is a simpler judge to compare with: let the answers **vote**, and take the
    most common one. The chart shows how accurate the training data would be for each
    way of choosing one answer per question, if we had generated only the first N.
    """)


@app.cell
def _(Counter, checked, final_answer, plt):
    def _vote(r, n):
        """Position of the first answer that gives the most common number."""
        answers = [final_answer(c) for c in r["completions"][:n]]
        return answers.index(Counter(answers).most_common(1)[0][0])


    _ns = list(range(1, 9))
    _lines = {
        "Perfect judge": lambda r, n: any(r["right"][:n]),
        "AceMath": lambda r, n: r["right"][max(range(n), key=lambda j: r["rewards"][j])],
        "Most common answer": lambda r, n: r["right"][_vote(r, n)],
        "Random pick (average)": lambda r, n: sum(r["right"]) / 8,
    }
    _fig, _ax = plt.subplots(figsize=(8, 4.5))
    for (_name, _choose), _style in zip(_lines.items(), [":", "-", "-", "--"]):
        _values = [100 * sum(_choose(r, n) for r in checked) / len(checked) for n in _ns]
        _ax.plot(_ns, _values, _style, marker="o", label=f"{_name}: {_values[-1]:.1f}% at N=8")
    _ax.set(xlabel="answers per question (N)", ylabel="% of training answers right", ylim=(80, 100))
    _ax.grid(alpha=0.3)
    _ax.legend()
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    AceMath gets most of what a perfect judge would, and clearly beats voting. Voting
    can only find the right answer when Qwen usually gets it right. AceMath can
    sometimes spot a right answer that is outnumbered.

    Even a perfect judge stops at 95.2%, because 48 questions had no right answer to
    pick. `top_per_prompt` keeps one of those wrong answers anyway.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. The 17 misses

    On 17 mixed questions AceMath preferred a wrong answer. We read all of them. In
    9, the answer it picked is simply wrong. In the other 8, we think the answer can
    be defended, and the question or the key is part of the problem.

    These verdicts are our own reading, and some are close calls. Read a few and see
    whether you agree.
    """)


@app.cell
def _():
    # Our reading of each miss: (can the picked answer be defended?, why)
    MISSES = {
        108: (True, "Key gives the cost of one day; the question asks about all 14"),
        129: (False, "Divides by 6 customers, but only 5 of every 6 pay"),
        181: (True, "'How long has it grown' can mean years; the key means meters"),
        218: (True, "$3.50 is right; the key counts in cents"),
        229: (True, "375 feet is right; the key counts 25-foot sections"),
        338: (False, "Counts the turn-back trip as 14 miles instead of 10"),
        407: (False, "Gives Milford's age now, not in 3 years"),
        409: (False, "Gives cars per day instead of the total"),
        459: (True, "The two sides read '2/5 less' differently"),
        486: (True, "Averages over 7 days; the key uses 5"),
        604: (False, "Forgets that all the Christmas presents come in December"),
        760: (False, "Makes one batch per guest, but a batch serves two"),
        902: (True, "Reads 'an equal number' as 180; the key uses the 120 left over"),
        921: (False, "Cut off at 512 tokens, before the final answer"),
        927: (False, "Counts the 20 invited friends twice"),
        951: (True, "Counts Michonne at her own party; the key doesn't"),
        997: (False, "Gives each fish one eye"),
    }
    return (MISSES,)


@app.cell
def _(MISSES, checked, final_answer, mixed, mo):
    assert {i for i, r in enumerate(checked) if r in mixed and not r["right"][r["pick"]]} == set(MISSES)
    mo.ui.table(
        [
            {
                "question": i,
                "key": checked[i]["answer"],
                "AceMath's pick": final_answer(checked[i]["completions"][checked[i]["pick"]]),
                "score": round(checked[i]["rewards"][checked[i]["pick"]], 2),
                "our verdict": "can be defended" if ok else "wrong",
                "why": why,
            }
            for i, (ok, why) in MISSES.items()
        ],
        selection=None,
        page_size=17,
        wrapped_columns=["why"],
    )


@app.cell
def _(MISSES, mo):
    miss_pick = mo.ui.dropdown(
        options={f"question {i}": i for i in MISSES}, value="question 218", label="Read a miss"
    )
    miss_pick
    return (miss_pick,)


@app.cell
def _(checked, miss_pick, mo):
    _r = checked[miss_pick.value]
    _best_right = max((j for j in range(8) if _r["right"][j]), key=lambda j: _r["rewards"][j])
    mo.vstack(
        [
            mo.plain_text(_r["question"]),
            mo.md(f"Answer key: **{_r['answer']}**"),
            mo.accordion(
                {
                    f"AceMath's pick, score {_r['rewards'][_r['pick']]:.2f}": mo.plain_text(
                        _r["completions"][_r["pick"]]
                    ),
                    f"Best answer that matches the key, score {_r['rewards'][_best_right]:.2f}": mo.plain_text(
                        _r["completions"][_best_right]
                    ),
                }
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    So the 93.3% we measured is itself judged by something imperfect. We only read the
    misses, though. There may also be picks that matched the key with bad reasoning,
    which would push the number the other way.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Part 4: Did the model learn?

    ## 8. Test accuracy

    We trained four copies of Qwen, one on each selection. Then all four, and the
    original, answered GSM8K's 1,319 test questions. Training never used these, and
    AceMath plays no part: only the answer key counts.

    The bars show 95% confidence intervals.
    """)


@app.cell
def _(STRATEGIES, json, mo, results_dir):
    MODELS = ["untrained", *STRATEGIES]
    _files = {m: results_dir / "eval" / f"{m}.jsonl" for m in MODELS}
    mo.stop(
        not all(f.exists() for f in _files.values()),
        mo.callout("The test results are not in `results/eval/` yet.", kind="warn"),
    )
    tests = {m: [json.loads(line) for line in f.open()] for m, f in _files.items()}
    return MODELS, tests


@app.cell
def _(MODELS, plt, sqrt, tests):
    def _interval(right, total, z=1.96):
        """95% Wilson interval for a share, in percent."""
        p, d = right / total, 1 + z**2 / total
        mid = (p + z**2 / (2 * total)) / d
        half = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / d
        return 100 * (mid - half), 100 * (mid + half)


    _fig, _ax = plt.subplots(figsize=(8, 3.5))
    for _y, _m in enumerate(MODELS):
        _right, _total = sum(r["correct"] for r in tests[_m]), len(tests[_m])
        _low, _high = _interval(_right, _total)
        _color = "gray" if _m == "untrained" else "C0" if _m.startswith("top") else "C1"
        _ax.plot([_low, _high], [_y, _y], color=_color, linewidth=2)
        _ax.plot(100 * _right / _total, _y, "o", color=_color)
        _ax.annotate(
            f"{100 * _right / _total:.1f}%", (100 * _right / _total, _y),
            textcoords="offset points", xytext=(0, 7), ha="center",
        )
    _ax.set(yticks=range(len(MODELS)), yticklabels=MODELS, xlabel="% of test questions right")
    _ax.set_ylim(len(MODELS) - 0.5, -0.7)
    _ax.grid(axis="x", alpha=0.3)
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **It's a tie.** All five models land between 81.7% and 82.6%, and the intervals
    overlap almost completely. The highest score belongs to `random_per_prompt`, a
    control that never looked at AceMath's scores.

    The models also mostly succeed and fail on the same questions: all five got 971
    right and all five got 138 wrong. Only the other 210 can tell them apart.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Question by question

    Every model answered the same questions, so we can compare them more closely than
    two percentages allow. Questions where both are right, or both are wrong, say
    nothing about which is better. So we count only those where **one** was right.

    If two models were equally good, those would split about evenly. The p-value is how
    often a split at least this uneven would happen by chance (an exact McNemar test).
    We make six comparisons, so one low value alone isn't strong evidence.

    Here there are no low values. Choosing with AceMath didn't measurably beat choosing
    at random, and no trained model measurably beat the original.
    """)


@app.cell
def _(STRATEGIES, comb, mo, tests):
    def _compare(a, b):
        only_a = sum(x["correct"] and not y["correct"] for x, y in zip(tests[a], tests[b], strict=True))
        only_b = sum(y["correct"] and not x["correct"] for x, y in zip(tests[a], tests[b], strict=True))
        n = only_a + only_b
        tail = sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
        return {"A": a, "B": b, "only A right": only_a, "only B right": only_b,
                "p-value": round(min(1.0, 2 * tail), 3)}


    mo.ui.table(
        [
            _compare("top_per_prompt", "random_per_prompt"),
            _compare("top_k_overall", "random_k_overall"),
            *[_compare(s, "untrained") for s in STRATEGIES],
        ],
        selection=None,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Read them yourself.** Choose two models to list the questions where only one was
    right, then a question to read both answers.
    """)


@app.cell
def _(MODELS, mo, tests):
    model_a = mo.ui.dropdown(options=MODELS, value="top_per_prompt", label="A")
    model_b = mo.ui.dropdown(options=MODELS, value="untrained", label="B")
    test_pick = mo.ui.number(start=0, stop=len(tests["untrained"]) - 1, value=0, label="Test question")
    mo.hstack([model_a, model_b, test_pick], justify="start")
    return model_a, model_b, test_pick


@app.cell
def _(mo, model_a, model_b, test_pick, tests):
    _a, _b = tests[model_a.value], tests[model_b.value]
    _differ = [i for i, (x, y) in enumerate(zip(_a, _b)) if x["correct"] != y["correct"]]
    _x, _y = _a[test_pick.value], _b[test_pick.value]
    mo.vstack(
        [
            mo.accordion(
                {
                    f"{len(_differ)} questions where only one was right": mo.md(
                        ", ".join(map(str, _differ)) or "None"
                    )
                }
            ),
            mo.plain_text(_x["question"]),
            mo.md(f"Answer key: **{_x['gold']}**"),
            mo.accordion(
                {
                    f"{side}: {name}, answered {row['predicted']}, "
                    f"{'right' if row['correct'] else 'wrong'}": mo.plain_text(row["completion"])
                    for side, name, row in [("A", model_a.value, _x), ("B", model_b.value, _y)]
                },
                multiple=True,
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Takeaways

    **The judge worked, but the model didn't measurably improve.** AceMath raised the
    share of right answers in the training data from 84.0% to 93.5%
    (`random_per_prompt` against `top_per_prompt`). Test accuracy didn't follow: 82.6%
    against 82.3%.

    That doesn't prove the effect is zero. For that pair, the 95% interval for the gain
    from using the judge runs from about -2.0 to +1.3 points, so a small gain could
    still be hiding. We also trained each model only once.

    Why might it not have helped? We haven't tested these, but they fit what we saw:

    - **There was little to fix.** Qwen got all 8 answers right on 697 of the 1,000
      questions, so on those the judge had no wrong answers to avoid.
    - **The answers were Qwen's own.** Training on them can make good answers more
      likely, but it doesn't show the model a method it never used.
    - **It was one short round.** We generated once and trained for 250 small updates.

    What we'd keep from this:

    - **Always train a control.** `top_k_overall` scored 0.6 points above the original
      model. Alone, that could pass for a small win, but `random_per_prompt` gained 0.8
      without the judge.
    - **Check the judge before you train.** It takes only the scored answers and a
      key, and it shows how much better the training data could get.
    - **A good judge can't add what isn't there.** 48 questions had no right answer to
      pick.
    - **Read the failures.** About half of the judge's mistakes were partly the
      question's fault, or the answer key's.
    """)


if __name__ == "__main__":
    app.run()
