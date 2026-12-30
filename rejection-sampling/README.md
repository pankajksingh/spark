# The judge was right, but the model didn't improve: rejection sampling with a reward model

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/pankajksingh/spark/blob/main/rejection-sampling/rejection_sampling.py)

Here is a question from a set of grade-school math problems:

> Ravi has some coins. He has 2 more quarters than nickels and 4 more dimes than
> quarters. If he has 6 nickels, how much money does he have?

We asked a small language model, and one of its answers ended like this:

```text
Total money = 0.30 + 2.00 + 1.20 = 3.50
```

A second model, whose only job is to score answers, gave it **12.81**. Another answer
worked in cents and ended with 350. That one scored only **3.11**.

The answer key says `350`, so by the key, the scoring model picked the wrong one. But
$3.50 *is* 350 cents. Was the judge wrong, or the key?

We were about to train a model on this judge's choices, so we wanted to know how far
to trust it. It turned out to be a good judge. Then we trained on its choices, and the
model didn't measurably improve.

Everything here comes from one marimo notebook,
[`rejection_sampling.py`](rejection_sampling.py). Each section below points to the
matching notebook section, so you can read the story first and explore the details when
you want them.

## What we're doing

**Rejection sampling** is one of the simplest ways to improve a model with a reward
model:

1. **Generate.** The model answers each question 8 times. The answers differ because
   each next word is drawn at random, in proportion to its probability.
2. **Score.** A reward model reads each answer and gives it a number. Higher means
   better.
3. **Select.** We keep the best answers and throw the rest away.
4. **Train.** A fresh copy of the model learns to imitate the answers we kept.

The last step is ordinary supervised fine-tuning. The scores aren't used in it: once an
answer is kept, it counts as much as any other.

The setup:

- **Model we train:** `Qwen/Qwen3-1.7B`
- **Judge:** `nvidia/AceMath-7B-RM`, a reward model for math. It is never trained here,
  and never sees the answer key.
- **Questions:** [GSM8K](https://arxiv.org/abs/2110.14168), 1,000 for training and all
  1,319 test questions for testing
- **Training code:** the
  [RLHF Book's rejection sampling example](https://github.com/natolambert/rlhf-book/tree/main/code/rejection_sampling),
  plus our own script, not included here, to save every test answer
- **Hardware:** an NVIDIA DGX Spark. Generating and scoring 8,000 answers took about 84
  minutes, and each training run about 8.

GSM8K has an answer key, so why use a judge at all? Because most tasks don't have a key.
There is none for "write a helpful email". Here, the key lets us check the judge.

→ *Notebook sections 1–3*

## Four ways to choose

There are two natural ways to keep 1,000 of the 8,000 answers: the best answer to each
question, or the 1,000 best overall. Each gets a **control** that makes the same kind of
choice at random, ignoring the scores.

| Selection | What it keeps | Right answers | Questions covered |
|---|---|---|---|
| `top_per_prompt` | Best answer to each question | 935 | 1,000 |
| `random_per_prompt` | *Control:* a random answer to each | 840 | 1,000 |
| `top_k_overall` | 1,000 best answers overall | 983 | 288 |
| `random_k_overall` | *Control:* 1,000 random answers | 851 | 656 |

The judge clearly gives us cleaner training data. The controls will tell us whether that
matters: if a judged selection can't beat its control, the judge isn't helping.

→ *Notebook section 4*

## Grading the grader

If all 8 answers to a question are right, the judge can't choose badly. If all 8 are
wrong, it can't choose well. Only the **mixed** questions tell us anything:

| The 8 answers were | Questions |
|---|---|
| All right | 697 |
| **Mixed** | **255** |
| All wrong | 48 |

On those 255, AceMath's favorite was right **238 times (93.3%)**. A random pick would be
right 60.6% of the time.

There is also a judge that costs nothing: let the 8 answers vote, and take the most
common one. AceMath beats that too.

![With 8 answers per question, a perfect judge would get 95.2% of training answers right, AceMath 93.5%, the most common answer 88.7%, and a random pick 85.2%](images/judge-vs-vote.png)

Voting can only work when the model usually gets the question right. AceMath can
sometimes spot a right answer that is outnumbered.

Even a perfect judge stops at 95.2%, because 48 questions had no right answer to pick.

→ *Notebook section 6*

## The 17 misses

That leaves 17 questions where AceMath preferred an answer that the key calls wrong. We
read all of them.

In 9, it really did pick a bad answer. Try this one:

> Dan owns an ice cream shop and every sixth customer gets a free ice cream cone. Cones
> cost $2 each. If he sold $100 worth of cones, how many free ones did he give away?

He sold 50 cones, so is it 50 / 6, or about 8? That was AceMath's favorite, with a score
of 8.00. But the 50 cones he *sold* went to the 5 paying customers in every 6. There
were 60 customers, and **10** free cones. The one right answer scored -0.79.

In the other 8, we think the judge's pick can be defended. Ravi's coins are one of them.
In another, the question asks how long something has grown. The key wants meters, but the
answer gives years.

So the 93.3% is itself measured with an imperfect key. These verdicts are our own
reading, and some are close calls. We also read only the misses, so there may be picks
that matched the key with bad reasoning.

→ *Notebook sections 5 and 7*

## Did the model learn?

We trained four copies of Qwen, one on each selection. Then all four, and the original,
answered the 1,319 test questions. The judge plays no part here: only the answer key
counts.

![Test accuracy with 95% intervals: untrained 81.8%, top_per_prompt 82.3%, random_per_prompt 82.6%, top_k_overall 82.4%, random_k_overall 81.7%](images/test-accuracy.png)

**It's a tie.** The lines are 95% confidence intervals, and they overlap almost
completely. The highest score belongs to a control that never looked at the judge's
scores.

Every model answered the same questions, so we can also compare them one question at a
time. All five got 971 right, and all five got 138 wrong. Only the other 210 can tell
them apart, and they split almost evenly:

| A | B | Only A right | Only B right | p-value |
|---|---|---|---|---|
| `top_per_prompt` | `random_per_prompt` | 58 | 63 | 0.716 |
| `top_k_overall` | `random_k_overall` | 52 | 43 | 0.412 |

The p-value is how often a split at least this uneven would happen by chance. Neither
split is unusual, and neither are the ones against the original model.

→ *Notebook sections 8–9*

## Why didn't it help?

The judge raised the share of right answers in the training data from 84.0% to 93.5%.
Test accuracy didn't follow. We haven't tested why, but these reasons fit what we saw:

- **There was little to fix.** On 697 of the 1,000 questions all 8 answers were already
  right, so the judge had no wrong answers to avoid.
- **The answers were the model's own.** Training on them can make good answers more
  likely, but it doesn't show the model a method it never used.
- **It was one short round.** We generated once and trained for 250 small updates.

This also doesn't prove that the effect is zero. For `top_per_prompt` against its
control, the 95% interval for the gain runs from about -2.0 to +1.3 points, so a small
gain could still be hiding. And we trained each model only once.

Two experiments would tell us more: a model or a set of questions with more room to
improve, and several rounds, where each round generates new answers from the newly
trained model.

→ *Notebook section 10*

## Takeaways

- **A good judge isn't enough.** Ours was right 93.3% of the time when it had a real
  choice, and the model still didn't measurably improve.
- **Always train a control.** `top_k_overall` scored 0.6 points above the original
  model. Alone, that could pass for a small win, but a control gained 0.8 without the
  judge.
- **Check the judge before you train.** It takes only the scored answers and a key, and
  it shows how much better the training data could get.
- **Read the failures.** About half of the judge's mistakes were partly the question's
  fault, or the key's.
- **A judge can't add what isn't there.** It can only choose among the answers the model
  wrote.

## Try it yourself

The quickest way in is the **Open in molab** badge at the top: it shows the notebook with
our saved outputs, no installation needed.

To explore it yourself, clone this repository and open
[`rejection_sampling.py`](rejection_sampling.py) in marimo. You can be the judge, browse
all 8,000 scored answers, read the 17 misses, and compare any two models on any test
question. It doesn't need a GPU, because it works from the saved results in
[`results/`](results/):

```bash
pip install marimo==0.26.1 matplotlib==3.11.2
marimo edit rejection_sampling.py
```

The notebook doesn't train the models. To do that yourself, use the RLHF Book's code:

```bash
git clone https://github.com/natolambert/rlhf-book.git
cd rlhf-book/code && uv sync
export WANDB_MODE=disabled
uv run python -m rejection_sampling.train --config rejection_sampling/configs/top_per_prompt.yaml
```

The first run generates and scores the answers, and the other three configs reuse them.
Each run ends with a quick test on 200 questions. To test on all 1,319, set
`max_test_samples: 1319` in a copy of the config. To keep the trained model, set
`save_checkpoint: true`.

Check the license before you build on this: AceMath-7B-RM is released for non-commercial
use only.
