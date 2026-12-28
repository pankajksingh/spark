# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo==0.26.1",
#     "matplotlib==3.11.2",
#     "transformers==5.24.1",
#     "accelerate==1.16.0",
#     "reasoning-gym==0.1.25",
#     "numpy",
#     "torch",
# ]
# ///
# torch is left unpinned: use the build that matches your GPU.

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
    # Can a model teach itself? SDPO on a word-reversal task

    We train `Qwen/Qwen3-1.7B` to spell words backward with **SDPO**
    (Self-Distillation Policy Optimization). There is no stronger teacher model
    and no worked solutions: the model learns from its own correct answers.

    The story has four parts:

    1. **Setup:** the task, and the plain Python code that checks answers.
    2. **How SDPO works:** one model, two prompts.
    3. **The run:** 200 training steps, and a reward curve that looks like success.
    4. **What did it learn?** We test checkpoints on words the model never
       trained on, read the responses, and find that the reward curve told only
       part of the story.

    **How to run.** Everything here loads from the saved results of our run, in
    `results/`, so you don't need a GPU. The training run took about 16 hours on
    an NVIDIA DGX Spark.
    """)


@app.cell
def _():
    import json
    from collections import Counter

    import matplotlib.pyplot as plt
    import reasoning_gym as rg
    from reasoning_gym.utils import SYSTEM_PROMPTS, extract_answer

    return SYSTEM_PROMPTS, extract_answer, json, plt, rg


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Part 1: Setup

    ## 1. Settings

    **Full** is the run this notebook reports. **Quick** is the short smoke test
    we ran first, to check that everything worked and to estimate the time. The
    results below always come from the full run, whichever you select.

    Three settings matter most for the story:

    - `num_rollouts`: the model answers each question **8 times**.
    - `prompts_per_step`: each weight update uses **16 questions** that have at
      least one correct answer.
    - `max_new_tokens`: a response is **cut off at 512 tokens**, thinking included.
    """)


@app.cell
def _(mo):
    mode = mo.ui.radio(options=["quick", "full"], value="quick", label="Run size")
    mode
    return (mode,)


@app.cell
def _(mo, mode):
    MODEL_ID = "Qwen/Qwen3-1.7B"
    _quick = mode.value == "quick"
    cfg = {
        "num_steps": 5 if _quick else 200,
        "prompts_per_step": 2 if _quick else 16,
        "num_rollouts": 8,
        "max_new_tokens": 512,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "kl_top_k": 20,
        "learning_rate": 1e-6,
        "max_norm": 1.0,
        "seed": 42,
    }
    mo.ui.table([{"setting": k, "value": str(v)} for k, v in cfg.items()], selection=None)
    return (cfg,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The task and the verifier

    The questions come from [Reasoning Gym](https://github.com/open-thought/reasoning-gym),
    which picks a word of 3 to 10 letters and asks for it backward. That sounds
    trivial, but language models read text in chunks, not letters, so a small
    model has to spell the word out and keep track of every letter.
    """)


@app.cell
def _(cfg, mo, rg):
    task = rg.create_dataset(
        "spell_backward", size=10_000, seed=cfg["seed"] + 1, min_word_len=3, max_word_len=10
    )
    mo.ui.table(
        [{"question": task[i]["question"], "answer": task[i]["answer"]} for i in range(5)],
        selection=None,
    )
    return (task,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The system prompt tells the model how to lay out its response. Notice the
    `<answer>` tag: it matters later.

    Reasoning Gym calls this prompt `DeepSeekZero` because it follows the one used
    to train DeepSeek-R1-Zero. It is only text: our model is Qwen throughout.
    """)


@app.cell
def _(SYSTEM_PROMPTS, mo):
    mo.plain_text(SYSTEM_PROMPTS["DeepSeekZero"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The **verifier** is ordinary Python, not a model. It takes whatever is inside
    `<answer>...</answer>` and compares it with the reversed word. It never judges
    the thinking.
    """)


@app.cell
def _(extract_answer, task):
    def verify(response, word):
        """Plain code, not a model. 1.0 = fully correct; less = partial credit."""
        return float(task.score_answer(extract_answer(response), {"answer": word[::-1]}))

    return (verify,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Try it.** This response is modelled on real ones from the untrained model.
    `sulih` is the right answer for `hilus`, but the model used the answer itself
    as the tag. Change the last line to `<answer>sulih</answer>`, click outside the
    box, and watch the score.
    """)


@app.cell
def _(mo):
    response_box = mo.ui.text_area(
        value='<think>So the answer should be "sulih".</think>\n\n<sulih>',
        label="A response to: spell hilus backward",
        full_width=True,
    )
    response_box
    return (response_box,)


@app.cell
def _(mo, response_box, verify):
    score = verify(response_box.value, "hilus")
    mo.md(f"Score: **{score:.2f}** · {'can become the hint' if score >= 1.0 else 'cannot be the hint'}")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Part 2: How SDPO works

    ## 3. One model, two prompts

    For each question:

    1. **Write.** The model answers 8 times, seeing only the question. In this
       role it is the **student**.
    2. **Verify.** The verifier scores all 8. If none scores 1.0, the question is
       **skipped**.
    3. **Build the hint.** The first correct response goes into a second prompt:
       the question *plus* a correct solution. The same model reading this prompt
       is the **teacher**.
    4. **Score twice.** The model reads each of the 8 responses under both
       prompts, and gives its probabilities for every next token.
    5. **Update.** The student's probabilities are moved toward the teacher's.

    The teacher never writes an answer. It only says, at each point in the
    student's own text, what it would expect next now that it has seen a correct
    solution. The two passes share one set of weights, and no gradient flows
    through the teacher, so the model can't cheat by learning to ignore the hint.

    The loss is the reverse KL divergence, averaged over the response tokens:

    $$
    \mathrm{KL}(\text{student} \,\|\, \text{teacher}) =
    \sum_{v} p_{\text{student}}(v) \, \log \frac{p_{\text{student}}(v)}{p_{\text{teacher}}(v)}
    $$

    At each position it compares the student's 20 most likely tokens and puts
    everything else in one "tail" bucket.

    The reward never appears in the loss. Its only job is to decide **which
    response becomes the hint**.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Part 3: The run

    ## 4. A reward curve that looks like success

    We trained for 200 steps with the SDPO code from the
    [RLHF Book](https://github.com/natolambert/rlhf-book/tree/main/code/distillation),
    adding only checkpoint saving. The pale lines are single steps, and the solid
    lines average the last 10.
    """)


@app.cell
def _(json, mo, plt):
    _metrics = json.loads((mo.notebook_dir() / "results" / "metrics.json").read_text())


    def _smooth(key, window=10):
        """Average over the last few steps, to see the trend through the noise."""
        values = [m[key] for m in _metrics]
        return [
            sum(values[max(0, i - window + 1) : i + 1]) / len(values[max(0, i - window + 1) : i + 1])
            for i in range(len(values))
        ]


    _fig, _axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for _ax, _key, _color in zip(_axes, ["reward", "skipped"], ["C0", "C1"]):
        _ax.plot([m["step"] for m in _metrics], [m[_key] for m in _metrics], color=_color, alpha=0.3)
        _ax.plot([m["step"] for m in _metrics], _smooth(_key), color=_color)
        _ax.set_ylabel(_key)
        _ax.grid(alpha=0.3)
    _axes[-1].set_xlabel("training step")
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `reward` averages 0.66 over the first 20 steps and 0.82 over the last 20. It
    looks like the model is learning to reverse words.

    The lower curve is less comfortable. `skipped` counts questions thrown away
    because all 8 responses failed, and it went **up**, from about 7 per step to
    10.5. Skipped questions are left out of `reward`, and `reward` also gives
    partial credit for each letter in the right place. So we need a cleaner test.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Part 4: What did it learn?

    ## 5. A test on unseen words

    We picked 200 words that are not in any of the 10,000 training questions. The
    questions come from a fixed random seed, so we could regenerate them, remove
    their words from Reasoning Gym's list of about 151,000, and draw 25 words of
    each length from 3 to 10 from what was left. Qwen may know these words from its
    original training, but our SDPO run never used them.

    The original model and four checkpoints each answered
    every word 4 times, giving 800 responses per model. Nothing is skipped, and
    there is no partial credit.
    """)


@app.cell
def _(json, mo):
    STEPS = [0, 50, 100, 150, 200]
    results_dir = mo.notebook_dir() / "results"
    evals = {
        s: [json.loads(line) for line in (results_dir / f"step_{s}.jsonl").open()] for s in STEPS
    }
    return STEPS, evals


@app.function
def percent(rows, test):
    return 100 * sum(test(r) for r in rows) / len(rows)


@app.cell
def _(STEPS, evals, plt):
    _fig, _ax = plt.subplots(figsize=(8, 4))
    _verified = [percent(evals[s], lambda r: r["correct"]) for s in STEPS]
    _ax.plot(STEPS, _verified, marker="o")
    for _s, _v in zip(STEPS, _verified):
        _ax.annotate(f"{_v:.1f}", (_s, _v), textcoords="offset points", xytext=(0, 8), ha="center")
    _ax.set(xlabel="training step", ylabel="% verified correct", ylim=(0, 100))
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Verified accuracy rises from **44.6% to 60.6%**, and most of the gain arrives
    in the first 50 steps. So it worked?

    Before celebrating, we read the responses.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Three words, three stories

    An average hides what happens to single words. Here are three, with the number
    of verified responses out of 4 at each checkpoint. We chose them because they
    show each pattern clearly; section 9 lists every candidate.
    """)


@app.cell
def _(STEPS, evals):
    def counts(word, test):
        """How many of the 4 responses pass, at each checkpoint."""
        return [sum(test(r) for r in evals[s] if r["word"] == word) for s in STEPS]


    return (counts,)


@app.cell
def _(STEPS, counts, mo):
    mo.ui.table(
        [
            {"story": story, "word": w, "answer": w[::-1]}
            | {f"step {s}": f"{n}/4" for s, n in zip(STEPS, counts(w, lambda r: r["correct"]))}
            for story, w in [
                ("learned format", "hilus"),
                ("learned skill", "radiance"),
                ("got worse", "shadowfoot"),
            ]
        ],
        selection=None,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now read the responses themselves (the last 300 characters of each):

    - **`hilus`**, step 0 then step 200. Was the model ever wrong about the letters?
    - **`radiance`**, step 0 then step 200. This one really was wrong at first.
    - **`shadowfoot`**, step 0 then step 200. At step 200 the thinking lists the
      letters correctly, then loses an `o` when joining them: `toofwdahs`. All four
      responses make the same mistake.
    """)


@app.cell
def _(STEPS, evals, mo):
    word_pick = mo.ui.dropdown(
        options=sorted({r["word"] for r in evals[0]}), value="hilus", label="Word"
    )
    step_pick = mo.ui.dropdown(
        options={f"step {s}": s for s in STEPS}, value="step 0", label="Checkpoint"
    )
    mo.hstack([word_pick, step_pick], justify="start")
    return step_pick, word_pick


@app.cell
def _(evals, mo, step_pick, word_pick):
    mo.vstack(
        [
            mo.vstack(
                [
                    mo.md(f"**{'Correct' if r['correct'] else 'Scored as wrong'}** · {r['n_tokens']} tokens"),
                    mo.plain_text(r["text"][-300:]),
                ]
            )
            for r in evals[step_pick.value]
            if r["word"] == word_pick.value
        ],
        gap=1.5,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. The twist: it mostly learned the format

    `hilus` scored 0 out of 4 at step 0, yet all four responses had the right
    letters. They wrote `<sulih>` instead of `<answer>sulih</answer>`.

    That was common. At step 0, 180 of the 800 responses finished without an
    `<answer>` tag, and 119 of those ended with the right answer anyway. So we
    count again, this time accepting a right answer with or without the tag.
    """)


@app.function
def right_letters(r):
    """Correct, or finished without the tag but with the right answer at the end."""
    untagged = not r["has_answer"] and not r["cut_off"]
    return r["correct"] or (untagged and r["word"][::-1].lower() in r["text"][-150:].lower())


@app.cell
def _(STEPS, evals, plt):
    _fig, _ax = plt.subplots(figsize=(8, 4))
    _strict = [percent(evals[s], lambda r: r["correct"]) for s in STEPS]
    _lenient = [percent(evals[s], right_letters) for s in STEPS]
    _ax.plot(STEPS, _strict, marker="o", label="Right answer, in the tag")
    _ax.plot(STEPS, _lenient, marker="o", linestyle="--", label="Right answer, tag or no tag")
    _ax.fill_between(STEPS, _strict, _lenient, alpha=0.15)
    _ax.set(xlabel="training step", ylabel="% of 800 responses", ylim=(0, 100))
    _ax.legend()
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The dashed line barely moves: **59.5% to 60.6%**. The model could already
    reverse about 60% of these words. The shaded gap is what training closed: the
    habit of putting the answer where the verifier looks.

    This follows from how SDPO works. Only a tagged answer can score 1.0, so
    **every hint shows the tag**. After reading one, the teacher strongly expects
    `<answer>`, and the same few tokens fix every response, whatever the word.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Was there any skill underneath?

    The same tag-or-no-tag count, split by word length:
    """)


@app.cell
def _(STEPS, evals, mo):
    _groups = {"3-6": (3, 6), "7-9": (7, 9), "10": (10, 10)}
    mo.ui.table(
        [
            {"letters": name}
            | {
                f"step {s}": round(
                    percent([r for r in evals[s] if lo <= r["length"] <= hi], right_letters), 1
                )
                for s in STEPS
            }
            for name, (lo, hi) in _groups.items()
        ],
        selection=None,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **3-6 letters:** no change from start to finish.
    - **7-9 letters:** up about 7 points. This is where the model is sometimes
      right, so it has both hints and mistakes to learn from. The gain may be real,
      but chance could plausibly produce one this size.
    - **10 letters:** down 13 points, on only 25 words.

    The drop on long words points at a weak spot. If all 8 responses to a question
    are wrong, it is skipped and there is no hint. Once the model is
    *consistently* wrong about a word, as with `shadowfoot`, SDPO has nothing to
    correct it with.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. How we chose the example words

    We sorted words by rule, not by eye:

    - **learned format:** at least 3 of 4 had the right letters at step 0, but at
      most 1 was verified; all 4 were verified at step 200.
    - **learned skill:** 7-9 letters, at most 1 of 4 right at step 0 and at least 3
      at step 200, with or without the tag.
    - **got worse:** 10 letters, fewer right at step 200 than at step 0.

    Each list shows steps 0, 50, 100, 150 and 200.
    """)


@app.cell
def _(counts, evals):
    word_stats = []
    for _w in sorted({r["word"] for r in evals[0]}):
        _tag, _any = counts(_w, lambda r: r["correct"]), counts(_w, right_letters)
        if _any[0] >= 3 and _tag[0] <= 1 and _tag[-1] == 4:
            _kind = "learned format"
        elif 7 <= len(_w) <= 9 and _any[0] <= 1 and _any[-1] >= 3:
            _kind = "learned skill"
        elif len(_w) == 10 and _any[-1] < _any[0]:
            _kind = "got worse"
        else:
            _kind = "other"
        word_stats.append(
            {"kind": _kind, "word": _w, "in tag": str(_tag), "any format": str(_any),
             "change": _any[-1] - _any[0]}
        )
    return (word_stats,)


@app.cell
def _(mo, word_stats):
    mo.ui.table(
        sorted(
            [w for w in word_stats if w["kind"] != "other"],
            key=lambda w: (w["kind"], -abs(w["change"])),
        ),
        selection=None,
        page_size=20,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With 4 responses per word, some words rise or fall by luck, so the opposite
    cases matter too. Against the 8 words of 7-9 letters that "learned skill", 4
    went the other way, from at least 3 right to at most 1. Against the 13
    ten-letter words that got worse, 3 improved.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Takeaways

    - **SDPO makes a model more like its own successful responses.** Whatever
      separates its successes from its failures is what it learns. Here that was
      mostly the answer tag.
    - **A reward measures everything the verifier checks.** Ours checked "right
      *and* in the right format", and format was the easier part to learn.
    - **Read the failures.** The accuracy chart said "learned to reverse words".
      The responses said "learned to use the tag".
    - **Watch what a metric leaves out.** `reward` ignored skipped questions, and
      those were increasing.
    - **No success, no lesson.** SDPO can only learn from questions the model
      sometimes gets right.

    This is one run on one task. It doesn't show that SDPO can teach *only* format.
    A good next experiment is to start from a model that already uses the tag, and
    see what SDPO teaches then.
    """)


if __name__ == "__main__":
    app.run()
