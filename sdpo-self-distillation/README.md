# Can a model teach itself? SDPO, and what it really learned

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/pankajksingh/spark/blob/main/sdpo-self-distillation/sdpo.py)

Here is a small language model asked to spell `radiance` backward. The right
answer is `ecnaidar`:

```text
Yes, that's correct. So the answer should be "ecanidr".
</think>

<answer>ecanidr</answer>
```

And here is the same model after training:

```text
Original word has 8 letters. Reversed, it should also have 8.
Yes, that's correct. So the answer is "ecnaidar".
</think>

<answer>ecnaidar</answer>
```

Before training, it got this word wrong 4 times out of 4. After training, it got
it right 4 times out of 4. No stronger model taught it, and nobody wrote
solutions for it. It learned from its own correct answers.

That's the story the training curves told us, too. Then we read more of the
responses, and found that most of what the model had learned was something else.

Everything here comes from one marimo notebook, [`sdpo.py`](sdpo.py). Each section
below points to the matching notebook section, so you can read the story first and
explore the details when you want them.

## What we're doing

**Distillation** trains a student model to match a teacher's *probabilities* for
every next token, not just the tokens it picked. The teacher is usually a bigger
model.

**SDPO** (Self-Distillation Policy Optimization,
[Hübotter et al., 2026](https://arxiv.org/abs/2601.20802)) drops the bigger model.
The teacher is the same model, given a hint: a correct answer that it wrote itself.

The setup:

- **Model:** `Qwen/Qwen3-1.7B`, as both student and teacher
- **Task:** spell a word of 3 to 10 letters backward, from
  [Reasoning Gym](https://github.com/open-thought/reasoning-gym)
- **Training code:** the
  [RLHF Book's distillation example](https://github.com/natolambert/rlhf-book/tree/main/code/distillation),
  with checkpoint saving added
- **Hardware:** an NVIDIA DGX Spark. 200 training steps took about 16 hours and
  about 15 GB of memory.

Reversing a word sounds trivial, but a language model reads text in chunks, not
letters. It has to spell the word out and keep track of every letter.

Each answer is checked by a **verifier**. This is ordinary Python, not a model: it
takes whatever is inside `<answer>...</answer>` and compares it with the reversed
word. Remember that tag.

→ *Notebook sections 1–2*

## One model, two prompts

For each question, SDPO does this:

1. **Write.** The model answers 8 times, seeing only the question. This is the
   **student**.
2. **Verify.** If none of the 8 is fully correct, the question is skipped.
3. **Build the hint.** The first correct response goes into a second prompt: the
   question *plus* a correct solution. The same model reading this prompt is the
   **teacher**.
4. **Score twice.** The model reads all 8 responses again under each prompt, and
   gives its probabilities for every next token.
5. **Update.** The student's probabilities move toward the teacher's.

The part that took us longest to see is that **the teacher never writes an
answer**. It reads the student's own text and says, at each point, what it would
expect next. Say the word is `cat` and the student has written `t`, then goes wrong
(the numbers are invented, to show the idea):

| Next letter | Student | Teacher, having seen `tac` |
|---|---|---|
| `c` | 60% | 5% |
| `a` | 35% | 90% |

Nobody marked this letter as the mistake. The disagreement shows it. The training
loss is the size of that disagreement (the KL divergence), averaged over every token
of the response, thinking included.

Two more things that helped us:

- **Scoring isn't generating.** Writing a response takes one model call per token.
  Scoring one that already exists takes a single call for all of it.
- **The reward isn't in the loss.** It only decides which response becomes the hint.

→ *Notebook section 3*

## The run

![Reward rises from about 0.5 to 0.8 over 200 steps, while skipped questions rise from about 7 to 10 per step](images/training-run.png)

The reward averages 0.66 over the first 20 steps and 0.82 over the last 20. It looks
like a success.

The lower curve is less comfortable. It counts the questions skipped because all 8
answers failed, and it goes *up*, from about 7 per step to 10.5. Skipped questions
are left out of the reward, and the reward also gives partial credit for each letter
in the right place. We needed a cleaner test.

→ *Notebook section 4*

## A cleaner test

We took 200 words that are not in any of the 10,000 training questions, 25 of each
length. The original model and four checkpoints answered each word 4 times. Nothing
is skipped, and there is no partial credit.

![Verified accuracy: 44.6% at step 0, 58.0% at step 50, then about 60.8%](images/verified-accuracy.png)

From **44.6% to 60.6%** on words it never trained on, with most of the gain in the
first 50 steps. So it worked?

→ *Notebook section 5*

## The twist: it mostly learned the format

Then we read the responses. Here is the original model on `hilus`:

```text
Yes, that's correct. So the answer should be "sulih".
</think>

<sulih>
```

`sulih` is right. But the model wrote `<sulih>` instead of `<answer>sulih</answer>`,
so the verifier found no answer and scored it 0. It did this in all 4 responses.

It was common. Of the original model's 800 responses, 180 finished without an
`<answer>` tag, and **119 of those ended with the right answer anyway**. So we
counted again, accepting a right answer with or without the tag:

![With the tag, accuracy rises from 44.6% to 60.6%. With or without it, accuracy stays near 60%](images/tag-or-no-tag.png)

| | Step 0 | Step 200 |
|---|---|---|
| Right, in the tag | 44.6% | 60.6% |
| Right, tag or no tag | **59.5%** | **60.6%** |

The 16-point gain almost disappears. The model could already reverse about 60% of
these words. What it learned was to put the answer where the verifier looks.

Looking back, this is what SDPO should do. Only a tagged answer can score full marks,
so **every hint shows the tag**. After reading one, the teacher can be expected to
favor `<answer>` strongly, and the same few tokens fix every response, whatever the
word.

→ *Notebook sections 6–7*

## Was there any skill underneath?

Perhaps a little. This is the tag-or-no-tag count by word length:

| Letters | Step 0 | Step 200 | |
|---|---|---|---|
| 3–6 | 79.5% | 79.5% | no change |
| 7–9 | 45.0% | 52.3% | possibly a small gain |
| 10 | 23.0% | 10.0% | possibly a loss |

Words of 7 to 9 letters are where the model is right *sometimes*, so it has both
hints and mistakes to learn from. But a gain of this size could still be chance: 8 of
those words clearly improved, `radiance` among them, and 4 clearly got worse.

The 10-letter result rests on only 25 words, but one of them shows a real weak spot.
The original model reversed `shadowfoot` correctly 4 times out of 4. At step 200 it
was wrong 4 times out of 4, always in the same way:

```text
So the reversed word is T, O, O, F, W, O, D, A, H, S. That spells "toofwdahs".
```

It lists the letters correctly, then loses an `o` when it joins them. SDPO can't
repair that. Once every answer to a question is wrong, there is no hint, so the
question is skipped.

→ *Notebook sections 8–9*

## Takeaways

- **SDPO makes a model more like its own successful responses.** Whatever separates
  its successes from its failures is what it learns. Here, that was mostly the answer
  tag.
- **A reward measures everything the verifier checks.** Ours checked "right *and* in
  the right format", and format was the easier part to learn.
- **Read the failures.** The accuracy chart said "learned to reverse words". The
  responses said "learned to use the tag".
- **Watch what a metric leaves out.** The reward ignored skipped questions, and those
  were increasing.
- **No success, no lesson.** SDPO can only learn from questions the model sometimes
  gets right.

This is one run on one task, so it doesn't show that SDPO teaches *only* format. Two
experiments would tell us more: a clearer format instruction with no training at all,
and training that starts from a model that already uses the tag.

## Try it yourself

The quickest way in is the **Open in molab** badge at the top: it shows the notebook
with our saved outputs, no installation needed.

To explore it yourself, clone this repository and open [`sdpo.py`](sdpo.py) in marimo.
You can edit a response and watch the verifier's score change, and read all 4,000 test
responses, by word and checkpoint. It doesn't need a GPU, because it works from the
saved results in [`results/`](results/):

```bash
pip install marimo==0.26.1 matplotlib==3.11.2 reasoning-gym==0.1.25
marimo edit sdpo.py
```

The notebook doesn't train the model. To run SDPO yourself, use the RLHF Book's code:

```bash
git clone https://github.com/natolambert/rlhf-book.git
cd rlhf-book/code && uv sync
uv run python -m distillation.train --config distillation/configs/sdpo.yaml
```

As published, that code doesn't save the trained model, so add checkpoint saving first
if you want to test it afterwards. For a quick check, set `num_steps: 5` and
`prompts_per_step: 2` in a copy of the config: ours took about 3 minutes.
